//! What happened in a replay, read once from the game's RAM as the replay plays (`video/DESIGN.md` "Replays"): every
//! frame's flags (menuing, scrolling, a room shown at rest), where its picture and Link are in the world, and every
//! room visit with the monsters the game spawned there. A replay's index is a durable artifact
//! (`assets::Assets::replay_index`): one pass over the replay, then read back.
//!
//! A **visit** starts on the frame `Room_EnterCommon` runs (game mode 4's init: walking or scrolling in, out of a
//! cave or a cellar, the level's start) and lasts until the next visit starts. Its monsters are the room's objects as
//! the game spawned them: each slot typed at the entry, taken on the frame its init ran (`ObjUninitialized` cleared;
//! as `zelda`'s `room_monsters` test reads the game), with the spawn position and facing the game gave it.

use crate::assets::RENDERER_VERSION;
use crate::canvas::{Canvas, Content, Item};
use crate::enemies::{cloud_animations, monster_animations};
use crate::replays::{link_centre, picture_origin};
use crate::{ROOM_H, ROOM_W, room_name, world};
use anyhow::Context;
use replay::{Player, Replay, StateKind};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use zcore::Rom;
use zelda::graphics::monsters::{Monster, starts_visible};
use zelda::graphics::{grid_of, level_block};
use zelda::screen::{Blank, Entering, Hold, Screen, Tracker, menuing};

/// The code an index's content comes from: this file, the overlay's placement of Link (`crate::replays`), what
/// `zelda::screen` reads of the game, the world's rooms and the dungeons' grids (`crate::world`, `crate::lib`), and
/// which spawned monsters start visible (`zelda::graphics::monsters`).
const INDEX_SOURCES: [&str; 6] = [
    include_str!("visits.rs"),
    include_str!("replays.rs"),
    zelda::screen::SOURCE,
    include_str!("world.rs"),
    include_str!("lib.rs"),
    zelda::graphics::monsters::SOURCE,
];

/// The SHA-1 of [`INDEX_SOURCES`]: a kept index made by other code is not read back.
pub static INDEX_CODE: LazyLock<String> =
    LazyLock::new(|| sha1_smol::Sha1::from(INDEX_SOURCES.concat()).digest().to_string());

/// A frame's flags: the frame was menuing ([`menuing`]).
pub const MENUING: u8 = 1;
/// A frame's flags: the frame was in a room scroll (game mode 7).
pub const SCROLLING: u8 = 2;
/// A frame's flags: its picture is a room being played in as it stands (game mode 5: not scrolling, not walking out
/// through a wall, which draws none of the room's objects, not a cave or a cellar, not blank, no curtain, not the item
/// submenu): the room as a run leaves it ([`crate::held`]).
pub const AT_REST: u8 = 4;

/// Frames a visit's monsters are waited for: an edge walk-in or a cloud waits a few, never this many.
const SPAWN_WINDOW: u32 = 900;

mod ram {
    pub const CUR_LEVEL: usize = 0x10;
    pub const ROOM_ID: usize = 0xEB;
    pub const OBJ_TYPE: usize = 0x34F;
    pub const OBJ_X: usize = 0x70;
    pub const OBJ_Y: usize = 0x84;
    pub const OBJ_DIR: usize = 0x98;
    pub const OBJ_STATE: usize = 0xAC;
    pub const OBJ_UNINITIALIZED: usize = 0x492;
}

/// One stay in a room: from the frame it was entered (replay frames) to the frame the next visit begins.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Visit {
    pub level: u8,
    pub room: u8,
    /// The replay frame `Room_EnterCommon` ran in.
    pub start: u32,
    /// The replay frame the next visit started (the replay's end for the last).
    pub end: u32,
    /// The room's monsters as spawned, by slot.
    pub monsters: Vec<Monster>,
}

/// A replay's index: its frames' flags, where its picture and Link are drawn on each, and its visits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayIndex {
    pub flags: Vec<u8>,
    /// Each frame: the centre of Link's sprite in the world as the overlay draws the frame (its picture's place
    /// plus where his sprite is drawn on it), None when the overlay draws nothing.
    pub link: Vec<Option<(i16, i16)>>,
    /// Each frame: the top-left of its play area in the world as the overlay draws it (the room's, sliding through a
    /// scroll from the room left to the room entered), None when the overlay draws nothing.
    pub picture: Vec<Option<(i16, i16)>>,
    pub visits: Vec<Visit>,
}

/// Whether a slot's type is one of the room's monsters (not a shot, an item, a tile object or the recorder's
/// whirlwind).
fn is_monster(kind: u8) -> bool {
    kind != 0 && kind < 0x53 && kind != 0x2E
}

/// A visit being read: the slots still to be seen spawn.
struct Open {
    visit: Visit,
    waiting: Vec<u8>,
}

/// The frames playing can begin at without playing what comes before: frame 0 and each KEYFRAME and CHECKPOINT the
/// replay recorded (a seek there restores the state).
pub(crate) fn part_starts(replay: &Replay) -> Vec<u32> {
    let frames = replay.frames();
    let mut starts: Vec<u32> = std::iter::once(0)
        .chain(
            replay
                .states()
                .filter(|s| matches!(s.kind, StateKind::Keyframe | StateKind::Checkpoint))
                .map(|s| s.frame),
        )
        .filter(|&f| f < frames)
        .collect();
    starts.sort_unstable();
    starts.dedup();
    starts
}

/// The CPU RAM after each frame `from..to` of the replay, played from the recorded state at `from`.
fn play_part(rom: Arc<Rom>, bytes: &[u8], from: u32, to: u32, done: &AtomicU64) -> anyhow::Result<Vec<[u8; 0x800]>> {
    let replay = Replay::parse(bytes.to_vec()).context("read the replay")?;
    let mut player = Player::open(rom, replay, &|name| {
        Err(std::io::Error::other(format!("the replay starts from state file {name}, which videos do not read")))
    })
    .context("play the replay")?;
    player.seek(from).with_context(|| format!("seek to frame {from}"))?;
    let mut rams = Vec::with_capacity((to - from) as usize);
    while player.frame() < to && player.step(false)? {
        rams.push(*player.nes().ram());
        done.fetch_add(1, Ordering::Relaxed);
    }
    Ok(rams)
}

/// What the index reads from each frame's RAM, in order.
struct Reader {
    frames: u32,
    flags: Vec<u8>,
    link: Vec<Option<(i16, i16)>>,
    picture: Vec<Option<(i16, i16)>>,
    track: Tracker,
    visits: Vec<Visit>,
    open: Option<Open>,
    entering: bool,
}

impl Reader {
    fn new(frames: u32) -> Reader {
        Reader {
            frames,
            flags: Vec::with_capacity(frames as usize),
            link: Vec::with_capacity(frames as usize),
            picture: Vec::with_capacity(frames as usize),
            track: Tracker::default(),
            visits: Vec::new(),
            open: None,
            entering: false,
        }
    }

    /// Frame `f`, its RAM as the frame left it.
    fn frame(&mut self, f: u32, ram: &[u8; 0x800]) {
        let read = self.track.after(ram);
        let scrolling = matches!(read.left, Screen::Scroll(_));
        let drawn = &read.drawn;
        let shown = matches!(drawn.screen, Screen::Play(hold) if hold != Some(Hold::Submenu));
        let at_rest = shown
            && drawn.offset == (0, 0)
            && drawn.blank == Blank::No
            && drawn.curtain.is_none()
            && drawn.place.is_some_and(|p| p.under.is_none());
        self.flags.push(
            (u8::from(menuing(ram)) * MENUING) | (u8::from(scrolling) * SCROLLING) | (u8::from(at_rest) * AT_REST),
        );
        self.link.push(link_centre(drawn).map(|(x, y)| (x as i16, y as i16)));
        self.picture.push(picture_origin(drawn).map(|(x, y)| (x as i16, y as i16)));
        // `Room_EnterCommon` runs in mode 4's init and leaves the mode updating.
        let entered = matches!(read.left, Screen::Entering(Entering::WalkingIn | Entering::RisingOut));
        if entered && !self.entering {
            if let Some(done) = self.open.take() {
                self.visits.push(Visit { end: f, ..done.visit });
            }
            let waiting = (1..=0x0Bu8).filter(|&s| is_monster(ram[ram::OBJ_TYPE + usize::from(s)])).collect();
            self.open = Some(Open {
                visit: Visit {
                    level: ram[ram::CUR_LEVEL],
                    room: ram[ram::ROOM_ID],
                    start: f,
                    end: self.frames,
                    monsters: Vec::new(),
                },
                waiting,
            });
        }
        self.entering = entered;
        if let Some(o) = self.open.as_mut()
            && !o.waiting.is_empty()
            && f - o.visit.start < SPAWN_WINDOW
        {
            o.waiting.retain(|&s| {
                let i = usize::from(s);
                let kind = ram[ram::OBJ_TYPE + i];
                if !is_monster(kind) {
                    return false; // gone before it was out (a Zol split, a kill on the edge)
                }
                // Patra's children come out one by one (state 0: not yet).
                if ram[ram::OBJ_UNINITIALIZED + i] != 0 || matches!(kind, 0x25 | 0x26) && ram[ram::OBJ_STATE + i] == 0 {
                    return true;
                }
                o.visit.monsters.push(Monster {
                    slot: s,
                    kind,
                    x: ram[ram::OBJ_X + i],
                    y: ram[ram::OBJ_Y + i],
                    dir: ram[ram::OBJ_DIR + i],
                    visible: starts_visible(kind, s),
                });
                false
            });
        }
    }

    fn finish(mut self) -> ReplayIndex {
        if let Some(done) = self.open {
            self.visits.push(done.visit);
        }
        for v in &mut self.visits {
            v.monsters.sort_by_key(|m| m.slot);
        }
        ReplayIndex { flags: self.flags, link: self.link, picture: self.picture, visits: self.visits }
    }
}

type PartResults = Mutex<BTreeMap<usize, anyhow::Result<Vec<[u8; 0x800]>>>>;

/// Index a replay's first `upto` frames (all of them: its length; `crate::horizon`). The emulation, the slow part,
/// is cut at the states the replay recorded (its keyframes and checkpoints: every part played from its own state,
/// side by side on the machine's cores, nothing drawn, keeping each frame's RAM); the RAM is then read in order, one
/// frame after another, as one pass would read it.
pub fn index(
    rom: Arc<Rom>,
    bytes: Vec<u8>,
    upto: u32,
    mut progress: impl FnMut(u32, u32),
) -> anyhow::Result<ReplayIndex> {
    let replay = Replay::parse(bytes.clone()).context("read the replay")?;
    let frames = crate::horizon::frames(replay.frames(), Some(upto));
    let parts = crate::horizon::parts(&replay, frames);
    let done = AtomicU64::new(0);
    let next = Mutex::new(0usize);
    let results: PartResults = Mutex::new(BTreeMap::new());
    let state = || {
        let guard = results.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        (guard.len(), guard.values().any(Result::is_err))
    };
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(parts.len());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let i = {
                        let mut next = next.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        let i = *next;
                        *next += 1;
                        i
                    };
                    let Some(&(from, to)) = parts.get(i) else { return };
                    let rams = play_part(Arc::clone(&rom), &bytes, from, to, &done);
                    let failed = rams.is_err();
                    results.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(i, rams);
                    if failed {
                        // No more parts start: the index fails with this part's error.
                        *next.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = parts.len();
                        return;
                    }
                }
            });
        }
        loop {
            let (finished, failed) = state();
            if finished == parts.len() || failed {
                break;
            }
            progress(done.load(Ordering::Relaxed) as u32, frames);
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    });
    let mut reader = Reader::new(frames);
    for (i, rams) in results.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
        let rams = rams?;
        let (from, to) = parts[i];
        anyhow::ensure!(rams.len() as u32 == to - from, "frames {from}-{to} of the replay played {}", rams.len());
        for (k, ram) in rams.iter().enumerate() {
            reader.frame(from + k as u32, ram);
        }
    }
    anyhow::ensure!(reader.flags.len() as u32 == frames, "the replay's {frames} frames read {}", reader.flags.len());
    progress(frames, frames);
    Ok(reader.finish())
}

/// A render's timeline over a replay: which replay frames it keeps, from its start, as frame numbers of its own.
#[derive(Clone, Debug)]
pub struct Timeline {
    start: u32,
    /// `kept[i]`: frames kept from `start` up to replay frame `start + i`.
    kept: Vec<u64>,
    /// The replay frame of each render frame.
    frames: Vec<u32>,
}

impl Timeline {
    /// The timeline of a render from replay frame `start` leaving out the frames whose flags have any bit of
    /// `leave_out` ([`MENUING`], [`SCROLLING`]).
    pub fn new(flags: &[u8], start: u32, leave_out: u8) -> Timeline {
        let mut kept = Vec::with_capacity(flags.len().saturating_sub(start as usize) + 1);
        let mut frames = Vec::new();
        kept.push(0);
        for (f, &bits) in flags.iter().enumerate().skip(start as usize) {
            if bits & leave_out == 0 {
                frames.push(f as u32);
            }
            kept.push(frames.len() as u64);
        }
        Timeline { start, kept, frames }
    }

    /// A render that keeps every replay frame from `start` up to `frames` (leaves none out).
    pub fn every(start: u32, frames: u32) -> Timeline {
        let frames: Vec<u32> = (start..frames.max(start)).collect();
        Timeline { start, kept: (0..=frames.len() as u64).collect(), frames }
    }

    /// A render that shows replay frames `frames` (increasing: a plan's, frames skipped where it fast-forwards).
    pub fn of_frames(frames: Vec<u32>) -> Timeline {
        let start = frames.first().copied().unwrap_or(0);
        let last = frames.last().copied().unwrap_or(start);
        let mut kept = Vec::with_capacity((last - start) as usize + 2);
        kept.push(0);
        let mut shown = 0usize;
        for f in start..=last {
            while shown < frames.len() && frames[shown] <= f {
                shown += 1;
            }
            kept.push(shown as u64);
        }
        Timeline { start, kept, frames }
    }

    /// The replay frame render frame `t` shows; None past the render's end.
    pub fn replay_frame(&self, t: u64) -> Option<u32> {
        usize::try_from(t).ok().and_then(|t| self.frames.get(t)).copied()
    }

    /// The render frame at which replay frame `f` would be shown (the first kept frame at or after it); 0 before
    /// the render's start.
    pub fn render_frame(&self, f: u32) -> u64 {
        let i = f.saturating_sub(self.start) as usize;
        self.kept[i.min(self.kept.len() - 1)]
    }

    /// The replay frame each render frame shows.
    pub fn frames(&self) -> &[u32] {
        &self.frames
    }
}

/// Frames on each side of a jump of Link's place that the camera takes to glide over it: a step through a doorway (16
/// pixels in one frame with the scroll left out) becomes a glide over twice this many frames, eased in and out.
pub const FOLLOW_REACH: usize = 16;
/// Frames a moment drawn elsewhere lasts at most: the first frames into a room draw Link at his place in the room
/// left (up to four); a departure of more than [`FOLLOW_CUT`] that comes back within this many frames is not a cut,
/// and the camera holds where he was through it.
pub const FOLLOW_SPIKES: usize = 4;
/// A move of Link's place by more than this in one frame (pixels) is a jump the camera glides over (he walks at most
/// 2 a frame): a doorway, a knock back.
pub const FOLLOW_JUMP: i32 = 4;
/// A jump of Link's place by more than this (pixels) is a cut: the camera follows him there at once (into a cave or a
/// cellar, a level's start, the screen wrap, a whirlwind).
pub const FOLLOW_CUT: i32 = 64;

/// Chebyshev distance between two places.
fn apart(a: (i32, i32), b: (i32, i32)) -> i32 {
    (a.0 - b.0).abs().max((a.1 - b.1).abs())
}

/// A camera's path that keeps Link in the middle of its view, one place a render frame of `timeline` (None where the
/// overlay draws nothing): Link's place each frame, held through the moments he is drawn elsewhere
/// ([`FOLLOW_SPIKES`]), exactly, but for his jumps (more than [`FOLLOW_JUMP`], up to [`FOLLOW_CUT`]), which the
/// camera glides over in 2 x [`FOLLOW_REACH`] frames centred on the jump, eased (the camera moves on as he moves on,
/// never back); a cut moves it at once.
pub fn follow_path(index: &ReplayIndex, timeline: &Timeline) -> Vec<Option<(f32, f32)>> {
    let raw: Vec<Option<(i32, i32)>> =
        timeline.frames().iter().map(|&f| index.link[f as usize].map(|(x, y)| (i32::from(x), i32::from(y)))).collect();
    let mut out = vec![None; raw.len()];
    let mut i = 0;
    while i < raw.len() {
        // A run of frames that draw Link.
        if raw[i].is_none() {
            i += 1;
            continue;
        }
        let start = i;
        while i < raw.len() && raw[i].is_some() {
            i += 1;
        }
        let mut run: Vec<(i32, i32)> = raw[start..i].iter().map(|p| p.expect("in the run")).collect();
        // Moments drawn elsewhere: away by more than a cut and back within FOLLOW_SPIKES frames. Back where his walk
        // goes on, the moment is bridged along it; back a jump away (a doorway), held, and the jump glided as any.
        let mut j = 1;
        while j < run.len() {
            let before = run[j - 1];
            if apart(run[j], before) > FOLLOW_CUT
                && let Some(back) = (j + 1..=(j + FOLLOW_SPIKES).min(run.len() - 1))
                    .find(|&k| apart(run[k], before) <= FOLLOW_CUT)
            {
                let after = run[back];
                let frames = (back - j + 1) as i32;
                let walked = apart(after, before) <= FOLLOW_JUMP * frames;
                for (n, p) in run[j..back].iter_mut().enumerate() {
                    let n = n as i32 + 1;
                    *p = if walked {
                        (before.0 + (after.0 - before.0) * n / frames, before.1 + (after.1 - before.1) * n / frames)
                    } else {
                        before
                    };
                }
                j = back;
            }
            j += 1;
        }
        // Pieces between cuts, each followed on its own.
        let mut from = 0;
        for j in 1..=run.len() {
            if j < run.len() && apart(run[j], run[j - 1]) <= FOLLOW_CUT {
                continue;
            }
            let piece = &run[from..j];
            // Its jumps: (frame, dx, dy).
            let jumps: Vec<(usize, i32, i32)> = (1..piece.len())
                .map(|k| (k, piece[k].0 - piece[k - 1].0, piece[k].1 - piece[k - 1].1))
                .filter(|&(_, dx, dy)| dx.abs().max(dy.abs()) > FOLLOW_JUMP)
                .collect();
            for (k, slot) in out[start + from..start + j].iter_mut().enumerate() {
                // Link's place with each jump taken out as it happens and put back as an eased glide around it.
                let (mut x, mut y) = (piece[k].0 as f32, piece[k].1 as f32);
                for &(at, dx, dy) in &jumps {
                    let done = f32::from(u8::from(k >= at));
                    let glide = ease((k as f32 - at as f32 + FOLLOW_REACH as f32 + 0.5) / (2 * FOLLOW_REACH) as f32);
                    x += (glide - done) * dx as f32;
                    y += (glide - done) * dy as f32;
                }
                *slot = Some((x, y));
            }
            from = j;
        }
    }
    out
}

/// A camera's path that keeps the room the picture shows in the middle of its view, one place a render frame of
/// `timeline` (None where the overlay draws nothing): the middle of the play area as the overlay draws it, so that
/// through a room scroll the camera moves from the room left to the room entered in the scroll's own frames (the
/// owner, Nov 30: "when the scrolling is done, we are centered on the new room"), and a cut (a cave's picture is
/// over its room; a whirlwind, the screen wrap) moves it at once.
pub fn room_path(index: &ReplayIndex, timeline: &Timeline) -> Vec<Option<(f32, f32)>> {
    let middle = |(x, y): (i16, i16)| (f32::from(x) + ROOM_W as f32 / 2.0, f32::from(y) + ROOM_H as f32 / 2.0);
    timeline.frames().iter().map(|&f| index.picture[f as usize].map(middle)).collect()
}

/// Smoothstep: 0 up to 0, 1 from 1, easing in and out between.
fn ease(s: f32) -> f32 {
    let s = s.clamp(0.0, 1.0);
    s * s * (3.0 - 2.0 * s)
}

/// Places run-length coded: `[x, y, count]`, x = -32768 where there is none.
fn places_to_json(places: &[Option<(i16, i16)>]) -> Vec<[i32; 3]> {
    let mut runs: Vec<[i32; 3]> = Vec::new();
    for p in places {
        let (x, y) = p.map_or((i32::from(i16::MIN), 0), |(x, y)| (i32::from(x), i32::from(y)));
        match runs.last_mut() {
            Some(run) if (run[0], run[1]) == (x, y) => run[2] += 1,
            _ => runs.push([x, y, 1]),
        }
    }
    runs
}

fn places_from_json(value: &serde_json::Value) -> anyhow::Result<Vec<Option<(i16, i16)>>> {
    let mut places = Vec::new();
    for run in value.as_array().context("places")? {
        let i = |k: usize| run[k].as_i64().context("a number");
        let p = (i(0)? != i64::from(i16::MIN)).then_some((i(0)? as i16, i(1)? as i16));
        places.extend(std::iter::repeat_n(p, i(2)? as usize));
    }
    Ok(places)
}

impl ReplayIndex {
    /// The index of the replay's first `upto` frames, as an index made to that horizon reads them
    /// (`crate::horizon`): its frames cut there, the visits begun before it, the last one ending there.
    pub fn truncated(mut self, upto: u32) -> ReplayIndex {
        let n = (upto as usize).min(self.flags.len());
        self.flags.truncate(n);
        self.link.truncate(n);
        self.picture.truncate(n);
        self.visits.retain(|v| v.start < upto);
        for v in &mut self.visits {
            v.end = v.end.min(upto);
        }
        self
    }

    /// The index as JSON: the flags run-length coded (`[flags, count]` pairs), Link's places and the pictures' too
    /// (`places_to_json`), each visit with its monsters as `[slot, kind, x, y, dir, visible]`.
    pub fn to_json(&self) -> serde_json::Value {
        let mut runs: Vec<[u32; 2]> = Vec::new();
        for &f in &self.flags {
            match runs.last_mut() {
                Some(run) if run[0] == u32::from(f) => run[1] += 1,
                _ => runs.push([u32::from(f), 1]),
            }
        }
        let visits: Vec<serde_json::Value> = self
            .visits
            .iter()
            .map(|v| {
                let monsters: Vec<[u8; 6]> =
                    v.monsters.iter().map(|m| [m.slot, m.kind, m.x, m.y, m.dir, u8::from(m.visible)]).collect();
                serde_json::json!({"level": v.level, "room": v.room, "start": v.start, "end": v.end,
                                   "monsters": monsters})
            })
            .collect();
        serde_json::json!({"frames": self.flags.len(), "flags": runs, "link": places_to_json(&self.link),
                           "picture": places_to_json(&self.picture), "visits": visits})
    }

    pub fn from_json(value: &serde_json::Value) -> anyhow::Result<ReplayIndex> {
        let n = |v: &serde_json::Value| v.as_u64().context("a number");
        let mut flags = Vec::new();
        for run in value["flags"].as_array().context("flags")? {
            flags.extend(std::iter::repeat_n(n(&run[0])? as u8, n(&run[1])? as usize));
        }
        anyhow::ensure!(flags.len() as u64 == n(&value["frames"])?, "the flags do not cover the frames");
        let link = places_from_json(&value["link"]).context("link")?;
        anyhow::ensure!(link.len() == flags.len(), "Link's places do not cover the frames");
        let picture = places_from_json(&value["picture"]).context("picture")?;
        anyhow::ensure!(picture.len() == flags.len(), "the pictures' places do not cover the frames");
        let mut visits = Vec::new();
        for v in value["visits"].as_array().context("visits")? {
            let mut monsters = Vec::new();
            for m in v["monsters"].as_array().context("monsters")? {
                let b = |i: usize| n(&m[i]).map(|x| x as u8);
                monsters.push(Monster { slot: b(0)?, kind: b(1)?, x: b(2)?, y: b(3)?, dir: b(4)?, visible: b(5)? != 0 });
            }
            visits.push(Visit {
                level: n(&v["level"])? as u8,
                room: n(&v["room"])? as u8,
                start: n(&v["start"])? as u32,
                end: n(&v["end"])? as u32,
                monsters,
            });
        }
        Ok(ReplayIndex { flags, link, picture, visits })
    }
}

/// The monsters a replay is going to meet, on the world (`crate::world`), each room's on its own place: before a
/// room's first visit, the monsters of that visit as they spawned; from the end of each visit, those of the next one;
/// after its last visit, nothing. A visit's own time shows none (the replay is there). Each room's set is an item
/// shown during its frames of `timeline` (`Item::during`); `clouds` draws every monster as its spawn cloud.
/// Cellars and caves have no place of their own among the rooms and are left out. `replay` names the replay (its
/// file's SHA-1): with the index's code and the renderer's version it keys each animation by its content.
pub fn enemies_canvas(
    prg: &[u8],
    replay: &str,
    index: &ReplayIndex,
    timeline: &Timeline,
    clouds: bool,
) -> anyhow::Result<Canvas> {
    let mut canvas = Canvas::new(world::WIDTH, world::HEIGHT);
    let mut last_end: BTreeMap<(u8, u8), u32> = BTreeMap::new();
    for (n, v) in index.visits.iter().enumerate() {
        let from = last_end.insert((v.level, v.room), v.end).unwrap_or(0);
        let cellar = v.level > 0 && level_block(prg, grid_of(v.level)).d[usize::from(v.room)] & 0x3F >= 0x3E;
        let window = (timeline.render_frame(from), timeline.render_frame(v.start));
        if cellar || v.monsters.is_empty() || window.0 >= window.1 {
            continue;
        }
        let animations = if clouds {
            cloud_animations(prg, v.level, v.room, &v.monsters)
        } else {
            monster_animations(prg, v.level, v.room, &v.monsters)
        };
        if animations.is_empty() {
            continue;
        }
        let mut room = Canvas::new(ROOM_W, ROOM_H);
        for m in animations {
            let key = format!(
                "{replay}/index-{}/renderer-{RENDERER_VERSION}/visit-{n}/slot-{:02x}{}",
                &INDEX_CODE[..12],
                m.monster.slot,
                if clouds { "/cloud" } else { "" }
            );
            let mut item = Item::new(
                format!("slot-{:02x}", m.monster.slot),
                Content::Animation { key, animation: Arc::new(m.animation) },
                m.x,
                m.y,
            );
            item.z = -i32::from(m.monster.slot);
            room.add(item)?;
        }
        let (x, y) = world::room_origin(v.level, v.room);
        let mut item = Item::new(format!("visit-{n}-{}", room_name(v.level, v.room)), Content::Canvas(Arc::new(room)), x, y);
        item.during = Some(window);
        canvas.add(item)?;
    }
    Ok(canvas)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_timeline_numbers_the_frames_it_keeps() {
        // Frames 0-9 from replay frame 2; 4 and 5 menuing, 7 scrolling.
        let mut flags = vec![0u8; 10];
        (flags[4], flags[5], flags[7]) = (MENUING, MENUING, SCROLLING);
        let timeline = Timeline::new(&flags, 2, MENUING | SCROLLING);
        assert_eq!(timeline.frames(), [2, 3, 6, 8, 9]);
        // A replay frame left out shows at the next kept frame's place; before the start, at 0.
        let at: Vec<u64> = (0..=10).map(|f| timeline.render_frame(f)).collect();
        assert_eq!(at, [0, 0, 0, 1, 2, 2, 2, 3, 3, 4, 5]);
        assert_eq!(Timeline::new(&flags, 0, 0).frames().len(), 10, "nothing left out");
        assert_eq!((timeline.replay_frame(2), timeline.replay_frame(5)), (Some(6), None), "past the end: none");
        // A render leaving nothing out: frame t is replay frame start + t, up to the replay's end.
        let every = Timeline::every(5, 9);
        assert_eq!(every.frames(), [5, 6, 7, 8]);
        assert_eq!((every.replay_frame(0), every.replay_frame(3), every.replay_frame(4)), (Some(5), Some(8), None));
        assert_eq!((every.render_frame(7), every.render_frame(40)), (2, 4));
        assert!(Timeline::every(9, 5).frames().is_empty(), "a start past the end keeps nothing");
        // A plan's frames (a fast-forward's gaps) place replay frames as the index's timeline of the same frames does.
        let planned = Timeline::of_frames(vec![2, 3, 6, 8, 9]);
        assert_eq!((0..=10).map(|f| planned.render_frame(f)).collect::<Vec<_>>(), at);
        assert_eq!((planned.replay_frame(4), planned.replay_frame(5)), (Some(9), None));
    }

    /// An index whose Link stands at `link` frame by frame.
    fn index_of(link: Vec<Option<(i16, i16)>>) -> ReplayIndex {
        ReplayIndex { flags: vec![0; link.len()], picture: vec![None; link.len()], link, visits: Vec::new() }
    }

    fn along(index: &ReplayIndex) -> Vec<Option<(f32, f32)>> {
        follow_path(index, &Timeline::new(&index.flags, 0, 0))
    }

    #[test]
    fn the_path_glides_over_a_jump_and_cuts_at_a_cut() {
        // Walking right a pixel a frame, a doorway's 16-pixel step at frame 50, a cut (a cave) at 100, nothing drawn
        // from 140.
        let link: Vec<Option<(i16, i16)>> = (0..160i16)
            .map(|f| match f {
                0..50 => Some((100 + f, 50)),
                50..100 => Some((116 + f, 50)),
                100..140 => Some((1000, 700)),
                _ => None,
            })
            .collect();
        let path = along(&index_of(link.clone()));
        let at = |t: usize| path[t].expect("drawn");
        // Walking: exactly on Link, away from the jump.
        for t in [10, 30, 70, 90] {
            assert_eq!(at(t), (f32::from(link[t].unwrap().0), 50.0), "frame {t}");
        }
        // The jump: a glide, never back, at most a few pixels a frame.
        for t in 30..70 {
            let step = at(t + 1).0 - at(t).0;
            assert!((0.0..=3.0).contains(&step), "frame {t}: a step of {step}");
        }
        // The cut: there at once; nothing drawn, no place.
        assert_eq!(at(100), (1000.0, 700.0));
        assert!(path[140..].iter().all(Option::is_none));
    }

    #[test]
    fn the_path_ignores_a_moment_drawn_elsewhere() {
        // The first frames into a room draw Link where he stood in the room left, for up to four frames.
        let mut link: Vec<Option<(i16, i16)>> = (0..60).map(|f| Some((200 + f as i16, 80))).collect();
        for p in &mut link[30..33] {
            *p = Some((-50, 80));
        }
        let path = along(&index_of(link));
        for t in 28..36 {
            assert!((path[t].unwrap().0 - (200.0 + t as f32)).abs() <= 1.0, "frame {t}: {:?}", path[t]);
        }
    }

    #[test]
    fn an_index_reads_back_as_it_was_written() {
        let index = ReplayIndex {
            flags: vec![0, 0, MENUING, MENUING | SCROLLING, SCROLLING, AT_REST],
            link: vec![None, Some((-3, 7)), Some((-3, 7)), Some((4096, 2990)), None, None],
            picture: vec![None, Some((0, 0)), Some((0, -20)), Some((0, -20)), Some((256, 176)), None],
            visits: vec![
                Visit { level: 0, room: 0x77, start: 0, end: 4, monsters: Vec::new() },
                Visit {
                    level: 3,
                    room: 0x5b,
                    start: 4,
                    end: 6,
                    monsters: vec![Monster { slot: 2, kind: 0x0C, x: 0x40, y: 0x8D, dir: 8, visible: false }],
                },
            ],
        };
        assert_eq!(ReplayIndex::from_json(&index.to_json()).unwrap(), index);
    }
}

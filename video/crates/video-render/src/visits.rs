//! What happened in a replay, read once from the game's RAM as the replay plays (`video/DESIGN.md` "Replays"): every
//! frame's flags (menuing, scrolling) and every room visit with the monsters the game spawned there. A replay's
//! index is a durable artifact (`assets::Assets::replay_index`): one pass over the replay, then read back.
//!
//! A **visit** starts on the frame `Room_EnterCommon` runs (game mode 4's init: walking or scrolling in, out of a
//! cave or a cellar, the level's start) and lasts until the next visit starts. Its monsters are the room's objects as
//! the game spawned them: each slot typed at the entry, taken on the frame its init ran (`ObjUninitialized` cleared;
//! as `zelda`'s `room_monsters` test reads the game), with the spawn position and facing the game gave it.

use crate::canvas::{Canvas, Content, Item};
use crate::enemies::{cloud_animations, monster_animations};
use crate::replays::{SCROLL_MODE, Track, link_centre, menuing};
use crate::{ROOM_H, ROOM_W, room_name, world};
use anyhow::Context;
use replay::{Player, Replay};
use std::collections::BTreeMap;
use std::sync::Arc;
use zcore::Rom;
use zelda::graphics::monsters::Monster;
use zelda::graphics::{grid_of, level_block};

/// The index's format; a new one makes every kept index stale.
pub const INDEX_VERSION: u32 = 2;

/// A frame's flags: the frame was menuing ([`menuing`]).
pub const MENUING: u8 = 1;
/// A frame's flags: the frame was in a room scroll (game mode 7).
pub const SCROLLING: u8 = 2;

/// Frames a visit's monsters are waited for: an edge walk-in or a cloud waits a few, never this many.
const SPAWN_WINDOW: u32 = 900;

mod ram {
    pub const CUR_LEVEL: usize = 0x10;
    pub const GAME_MODE: usize = 0x12;
    pub const IS_UPDATING_MODE: usize = 0x11;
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

/// A replay's index: its frames' flags, where Link is drawn on each, and its visits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayIndex {
    pub flags: Vec<u8>,
    /// Each frame: the centre of Link's sprite in the world as the overlay draws the frame (its picture's place
    /// plus where his sprite is drawn on it), None when the overlay draws nothing.
    pub link: Vec<Option<(i16, i16)>>,
    pub visits: Vec<Visit>,
}

/// Whether the game draws an object of `kind` in `slot` once it is out (its spawn cloud over): not a Leever
/// underground, a Zora under water, the boulder spawner, a hidden Red Wizzrobe, a Wallmaster in the wall, Ganon, a
/// Patra child but the first. The same calls as the inits `zelda::graphics::monsters` ports.
pub fn starts_visible(kind: u8, slot: u8) -> bool {
    match kind {
        0x0F | 0x10 | 0x11 | 0x1F | 0x24 | 0x27 | 0x3E => false,
        0x25 | 0x26 => slot == 2,
        _ => true,
    }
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

/// Index a replay: one pass on the emulator, nothing drawn.
pub fn index(rom: Arc<Rom>, bytes: Vec<u8>, mut progress: impl FnMut(u32, u32)) -> anyhow::Result<ReplayIndex> {
    let replay = Replay::parse(bytes).context("read the replay")?;
    let frames = replay.frames();
    let mut player = Player::open(rom, replay, &|name| {
        Err(std::io::Error::other(format!("the replay starts from state file {name}, which videos do not read")))
    })
    .context("play the replay")?;
    let mut flags = Vec::with_capacity(frames as usize);
    let mut link = Vec::with_capacity(frames as usize);
    let mut track = Track::default();
    let mut visits: Vec<Visit> = Vec::new();
    let mut open: Option<Open> = None;
    let mut entering = false;
    while player.step(false)? {
        let f = player.frame() - 1;
        let ram = player.nes().ram();
        let mode = ram[ram::GAME_MODE];
        flags.push((u8::from(menuing(ram)) * MENUING) | (u8::from(mode == SCROLL_MODE) * SCROLLING));
        track = track.after(ram);
        link.push(link_centre(ram, &track).map(|(x, y)| (x as i16, y as i16)));
        // `Room_EnterCommon` runs in mode 4's init and leaves the mode updating.
        let entered = mode == 4 && ram[ram::IS_UPDATING_MODE] != 0;
        if entered && !entering {
            if let Some(done) = open.take() {
                visits.push(Visit { end: f, ..done.visit });
            }
            let waiting = (1..=0x0Bu8).filter(|&s| is_monster(ram[ram::OBJ_TYPE + usize::from(s)])).collect();
            open = Some(Open {
                visit: Visit {
                    level: ram[ram::CUR_LEVEL],
                    room: ram[ram::ROOM_ID],
                    start: f,
                    end: frames,
                    monsters: Vec::new(),
                },
                waiting,
            });
        }
        entering = entered;
        if let Some(o) = open.as_mut()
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
        if f % 4096 == 0 {
            progress(f, frames);
        }
    }
    if let Some(done) = open {
        visits.push(done.visit);
    }
    for v in &mut visits {
        v.monsters.sort_by_key(|m| m.slot);
    }
    progress(frames, frames);
    Ok(ReplayIndex { flags, link, visits })
}

/// A render's timeline over a replay: which replay frames it keeps, from its start, as frame numbers of its own.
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
/// A median over this many frames on each side first takes out the frames that draw Link where he is not for a
/// moment (the first frames into a room draw him at his place in the room left, up to four frames).
pub const FOLLOW_SPIKES: usize = 4;
/// A move of Link's place by more than this in one frame (pixels, after the median) is a jump the camera glides over
/// (he walks at most 2 a frame): a doorway, a knock back.
pub const FOLLOW_JUMP: i32 = 4;
/// A jump of Link's place by more than this (pixels, after the median) is a cut: the camera follows him there at once
/// (into a cave or a cellar, a level's start, the screen wrap, a whirlwind).
pub const FOLLOW_CUT: i32 = 64;

/// A camera's path that keeps Link in the middle of its view, one place a render frame of `timeline` (None where the
/// overlay draws nothing): Link's place each frame, without its momentary spikes (a median), exactly, but for his
/// jumps (more than [`FOLLOW_JUMP`], up to [`FOLLOW_CUT`]), which the camera glides over in
/// 2 x [`FOLLOW_REACH`] frames centred on the jump, eased (the camera moves on as he moves on, never back); a cut
/// moves it at once.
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
        let run: Vec<(i32, i32)> = raw[start..i].iter().map(|p| p.expect("in the run")).collect();
        let median: Vec<(i32, i32)> = (0..run.len())
            .map(|j| {
                let window = &run[j.saturating_sub(FOLLOW_SPIKES)..(j + FOLLOW_SPIKES + 1).min(run.len())];
                let mut xs: Vec<i32> = window.iter().map(|p| p.0).collect();
                let mut ys: Vec<i32> = window.iter().map(|p| p.1).collect();
                xs.sort_unstable();
                ys.sort_unstable();
                (xs[xs.len() / 2], ys[ys.len() / 2])
            })
            .collect();
        // Pieces between cuts, each followed on its own.
        let mut from = 0;
        for j in 1..=median.len() {
            let cut = j == median.len()
                || (median[j].0 - median[j - 1].0).abs().max((median[j].1 - median[j - 1].1).abs()) > FOLLOW_CUT;
            if !cut {
                continue;
            }
            let piece = &median[from..j];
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

/// Smoothstep: 0 up to 0, 1 from 1, easing in and out between.
fn ease(s: f32) -> f32 {
    let s = s.clamp(0.0, 1.0);
    s * s * (3.0 - 2.0 * s)
}

impl ReplayIndex {
    /// The index as JSON: the flags run-length coded (`[flags, count]` pairs), Link's places too (`[x, y, count]`,
    /// x = -32768 where nothing is drawn), each visit with its monsters as `[slot, kind, x, y, dir, visible]`.
    pub fn to_json(&self) -> serde_json::Value {
        let mut runs: Vec<[u32; 2]> = Vec::new();
        for &f in &self.flags {
            match runs.last_mut() {
                Some(run) if run[0] == u32::from(f) => run[1] += 1,
                _ => runs.push([u32::from(f), 1]),
            }
        }
        let mut link: Vec<[i32; 3]> = Vec::new();
        for p in &self.link {
            let (x, y) = p.map_or((i32::from(i16::MIN), 0), |(x, y)| (i32::from(x), i32::from(y)));
            match link.last_mut() {
                Some(run) if (run[0], run[1]) == (x, y) => run[2] += 1,
                _ => link.push([x, y, 1]),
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
        serde_json::json!({"frames": self.flags.len(), "flags": runs, "link": link, "visits": visits})
    }

    pub fn from_json(value: &serde_json::Value) -> anyhow::Result<ReplayIndex> {
        let n = |v: &serde_json::Value| v.as_u64().context("a number");
        let mut flags = Vec::new();
        for run in value["flags"].as_array().context("flags")? {
            flags.extend(std::iter::repeat_n(n(&run[0])? as u8, n(&run[1])? as usize));
        }
        anyhow::ensure!(flags.len() as u64 == n(&value["frames"])?, "the flags do not cover the frames");
        let mut link = Vec::new();
        for run in value["link"].as_array().context("link")? {
            let i = |k: usize| run[k].as_i64().context("a number");
            let p = (i(0)? != i64::from(i16::MIN)).then_some((i(0)? as i16, i(1)? as i16));
            link.extend(std::iter::repeat_n(p, i(2)? as usize));
        }
        anyhow::ensure!(link.len() == flags.len(), "Link's places do not cover the frames");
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
        Ok(ReplayIndex { flags, link, visits })
    }
}

/// The monsters a replay is going to meet, on the world (`crate::world`), each room's on its own place: before a
/// room's first visit, the monsters of that visit as they spawned; from the end of each visit, those of the next one;
/// after its last visit, nothing. A visit's own time shows none (the replay is there). Each room's set is an item
/// shown during its frames of `timeline` (`Item::during`); `clouds` draws every monster as its spawn cloud.
/// Cellars and caves have no place of their own among the rooms and are left out.
pub fn enemies_canvas(prg: &[u8], index: &ReplayIndex, timeline: &Timeline, clouds: bool) -> anyhow::Result<Canvas> {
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
            let key = format!("visit-{n}/slot-{:02x}{}", m.monster.slot, if clouds { "/cloud" } else { "" });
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

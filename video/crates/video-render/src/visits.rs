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
use crate::replays::{SCROLL_MODE, menuing};
use crate::{ROOM_H, ROOM_W, room_name, world};
use anyhow::Context;
use replay::{Player, Replay};
use std::collections::BTreeMap;
use std::sync::Arc;
use zcore::Rom;
use zelda::graphics::monsters::Monster;
use zelda::graphics::{grid_of, level_block};

/// The index's format; a new one makes every kept index stale.
pub const INDEX_VERSION: u32 = 1;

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

/// A replay's index: its frames' flags and its visits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayIndex {
    pub flags: Vec<u8>,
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
    let mut visits: Vec<Visit> = Vec::new();
    let mut open: Option<Open> = None;
    let mut entering = false;
    while player.step(false)? {
        let f = player.frame() - 1;
        let ram = player.nes().ram();
        let mode = ram[ram::GAME_MODE];
        flags.push((u8::from(menuing(ram)) * MENUING) | (u8::from(mode == SCROLL_MODE) * SCROLLING));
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
    Ok(ReplayIndex { flags, visits })
}

/// A render's timeline over a replay: which replay frames it keeps, from its start, as frame numbers of its own.
pub struct Timeline {
    start: u32,
    /// `kept[i]`: frames kept from `start` up to replay frame `start + i`.
    kept: Vec<u64>,
}

impl Timeline {
    /// The timeline of a render from replay frame `start` leaving out the frames whose flags have any bit of
    /// `leave_out` ([`MENUING`], [`SCROLLING`]).
    pub fn new(flags: &[u8], start: u32, leave_out: u8) -> Timeline {
        let mut kept = Vec::with_capacity(flags.len().saturating_sub(start as usize) + 1);
        let mut n = 0u64;
        kept.push(0);
        for &f in flags.iter().skip(start as usize) {
            n += u64::from(f & leave_out == 0);
            kept.push(n);
        }
        Timeline { start, kept }
    }

    /// The render frame at which replay frame `f` would be shown (the first kept frame at or after it); 0 before
    /// the render's start.
    pub fn render_frame(&self, f: u32) -> u64 {
        let i = f.saturating_sub(self.start) as usize;
        self.kept[i.min(self.kept.len() - 1)]
    }
}

impl ReplayIndex {
    /// The index as JSON: the flags run-length coded (`[flags, count]` pairs), each visit with its monsters as
    /// `[slot, kind, x, y, dir, visible]`.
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
        serde_json::json!({"frames": self.flags.len(), "flags": runs, "visits": visits})
    }

    pub fn from_json(value: &serde_json::Value) -> anyhow::Result<ReplayIndex> {
        let n = |v: &serde_json::Value| v.as_u64().context("a number");
        let mut flags = Vec::new();
        for run in value["flags"].as_array().context("flags")? {
            flags.extend(std::iter::repeat_n(n(&run[0])? as u8, n(&run[1])? as usize));
        }
        anyhow::ensure!(flags.len() as u64 == n(&value["frames"])?, "the flags do not cover the frames");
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
        Ok(ReplayIndex { flags, visits })
    }
}

/// The monsters a replay is going to meet, on the world (`crate::world`), each room's on its own place: before a
/// room's first visit, the monsters of that visit as they spawned; from the end of each visit, those of the next one;
/// after its last visit, nothing. A visit's own time shows none (the replay is there). Each room's set is an item
/// shown during its frames of `timeline` (`Item::during`); `clouds` draws every monster as its looping spawn cloud.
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

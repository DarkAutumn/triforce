//! An exploded replay (`video/DESIGN.md` "Scenes"): every room the replay plays in, all at once, each in its place in
//! the world, each looping its own frames (every visit's, one after another) on its own clock.
//!
//! The replay is played once, rendered: every frame the overlay draws ([`crate::replays::play_area_origin`]), never
//! the menuing, and the room scrolls only when asked for, is kept as its play area (256 x 176, NES colour indices)
//! and given to the room whose place it is drawn at (a cave's or the stairs' frames to the room they are drawn over;
//! a scroll's frames to the room it scrolls into, each drawn where the scroll had it). A room's loop is its frames in
//! the replay's order. Its clock is set so that the first frame of its first visit shows on the scene frame the
//! replay reaches it: following Link from room to room plays the game as it was played (a later visit to a room
//! comes round in the room's loop, not when the game came back).

use crate::canvas::{Canvas, Content, Item, Live, LiveFrame};
use crate::replays::{SCROLL_MODE, Track, menuing, play_area_origin};
use crate::{Image, ROOM_H, ROOM_W, world};
use anyhow::Context;
use replay::{Player, Replay};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use zcore::Rom;
use zcore::machine::PALETTE;

const SCREEN_W: usize = 256;
const PLAY_TOP: usize = 64;
const PLAY_H: usize = 176;
const PLAY: usize = SCREEN_W * PLAY_H;

/// One room's frames: each kept frame (its index in the exploded timeline) and where its picture is drawn from the
/// room's top-left.
#[derive(Debug)]
struct Room {
    level: u8,
    room: u8,
    origin: (i32, i32),
    frames: Vec<(u32, i16, i16)>,
}

/// What an explosion keeps of the replay (the menuing is always left out).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Keep {
    /// The room scrolls.
    pub scrolls: bool,
    /// The caves (game modes `$0B`, `$0C`: asm:ModeBCave_Init, asm:ModeCShortcut_Init); without them a cave visit
    /// leaves nothing in its room's loop.
    pub caves: bool,
    /// The black of the curtain on a level (mode 2's blank screen, mode 3's room opening from the middle); without it
    /// what the curtain hides is see-through.
    pub curtains: bool,
    /// The blank screens of going into or out of a cave or a cellar ([`blank_screen`]).
    pub blank_screens: bool,
}

impl Default for Keep {
    fn default() -> Keep {
        Keep { scrolls: true, caves: true, curtains: true, blank_screens: false }
    }
}

/// The part of the world an exploded replay's canvas covers: its rooms there, placed from its top-left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Map {
    World,
    Overworld,
    Dungeons,
}

impl Map {
    pub fn named(name: &str) -> Option<Map> {
        match name {
            "world" => Some(Map::World),
            "overworld" => Some(Map::Overworld),
            "dungeons" => Some(Map::Dungeons),
            _ => None,
        }
    }

    /// Its top-left in the world, and its size.
    fn area(self) -> (i32, i32, u32, u32) {
        match self {
            Map::World => (0, 0, world::WIDTH, world::HEIGHT),
            Map::Overworld => (world::OVERWORLD.0 as i32, world::OVERWORLD.1 as i32, 16 * ROOM_W, 8 * ROOM_H),
            Map::Dungeons => (world::DUNGEONS.0 as i32, world::DUNGEONS.1 as i32, world::WIDTH, 8 * ROOM_H),
        }
    }
}

/// A room whose loop is shorter than `under` frames holds its last frame until the loop lasts `to` frames (a room
/// crossed in a second looping fast is distracting).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hold {
    pub under: u32,
    pub to: u32,
}

/// A replay exploded: every kept frame's picture, and the rooms they are drawn in.
#[derive(Debug)]
pub struct Exploded {
    /// The kept frames' play areas, NES colour indices ([`CLEAR`] where see-through), one after another in the
    /// replay's order.
    pictures: Vec<u8>,
    /// The replay frame of each kept frame.
    replay_frames: Vec<u32>,
    /// The kept frames with see-through pixels, in order.
    see_through: Vec<u32>,
    rooms: Vec<Room>,
}

/// The code that decides what an explosion keeps: a kept explosion made by other code is not read back.
const SOURCES: [&str; 2] = [include_str!("explode.rs"), include_str!("replays.rs")];

/// A see-through pixel of a kept picture (NES colour indices are below 64).
const CLEAR: u8 = 0xFF;
/// `GameMode` (asm:GameMode).
const GAME_MODE: usize = 0x12;
/// The curtain's two columns, `ObjX[$0C]` and `ObjX[$0D]` (asm:Mode_UpdateCurtainEffect): each a play area tile
/// column + 1, the first moving left from `$10`, the second right from `$11`, a pair each step.
const CURTAIN_LEFT: usize = 0x7C;
const CURTAIN_RIGHT: usize = 0x7D;
const CAVE_MODES: [u8; 2] = [0x0B, 0x0C];

/// The play area's columns a frame drawn with `mode` and the curtain's columns `left`, `right` (what the frame before
/// left in RAM) shows of the room, when the curtain is in front of it: mode 2 (the level loading) shows none; mode 3
/// (asm:Mode3Unfurl_Update) the tile columns the curtain has drawn, `left + 1` to `right - 1` counted from 1 (the
/// columns stepped in a frame's update reach the picture the frame after: measured on 2.0.1.2's run). Else None.
fn curtain(mode: u8, left: u8, right: u8) -> Option<(usize, usize)> {
    match mode {
        2 => Some((0, 0)),
        3 => {
            let (x0, x1) = (usize::from(left) * 8, (usize::from(right).saturating_sub(1) * 8).min(SCREEN_W));
            Some(if x1 > x0 { (x0, x1) } else { (0, 0) })
        }
        _ => None,
    }
}

/// The game modes in which a cave or a cellar is gone into or left: the screen goes blank while the next one is laid
/// out (asm:ModeBCave_Init, asm:ModeCShortcut_Init, asm:Mode9Cellar_Init, asm:ModeALeaveCellar_Init).
const BLANKING_MODES: [u8; 4] = [0x09, 0x0A, 0x0B, 0x0C];

/// Whether a play area drawn in game `mode` is one of those blank screens: drawn in one of [`BLANKING_MODES`] and of
/// one colour all over (on 2.0.1.2's run: going into a cave its submodes 1-6, out of one 1-7, out of a cellar 4-9,
/// into one from 3; no submode rule fits all four, and play in a room never draws a single colour).
fn blank_screen(mode: u8, play: &[u8]) -> bool {
    BLANKING_MODES.contains(&mode) && play.iter().all(|&p| p == play[0])
}

/// Leaving a cave or a cellar (asm:ModeALeaveCellar_Init).
const LEAVE_MODE: u8 = 0x0A;

/// Whether a frame drawn in game `mode` (`blank`: [`blank_screen`]) shows a cave, the frame before having shown one
/// or not (`was`): every frame of the cave modes, and the frames of leaving one before its screen goes blank (on
/// 2.0.1.2's run the first two still show the cave; leaving a cellar is the same mode, but never from a cave).
fn cave_after(was: bool, mode: u8, blank: bool) -> bool {
    CAVE_MODES.contains(&mode) || (mode == LEAVE_MODE && was && !blank)
}

/// How far the explosion being made has got: replay frames played << 32 | frames.
static PROGRESS: AtomicU64 = AtomicU64::new(0);

/// How far the replay being exploded has got: (replay frames played, frames).
pub fn progress() -> (u32, u32) {
    let p = PROGRESS.load(Ordering::Relaxed);
    ((p >> 32) as u32, p as u32)
}

/// The world cell (column, row) of a picture drawn at `(x, y)`, its top-left rounded to the room it is in.
fn cell(x: i32, y: i32) -> (i32, i32) {
    (x.div_euclid(ROOM_W as i32), y.div_euclid(ROOM_H as i32))
}

/// A kept frame being exploded: its room cell, where its picture is drawn, the room the overlay shows.
type Placed = ((i32, i32), (i32, i32), (u8, u8));

impl Exploded {
    /// Play the replay once and explode it, keeping what `keep` says.
    pub fn new(rom: Arc<Rom>, bytes: Vec<u8>, keep: Keep) -> anyhow::Result<Exploded> {
        let replay = Replay::parse(bytes).context("read the replay")?;
        let frames = replay.frames();
        let mut player = Player::open(rom, replay, &|name| {
            Err(std::io::Error::other(format!("the replay starts from state file {name}, which videos do not read")))
        })
        .context("play the replay")?;
        let mut track = Track::default();
        let mut pictures = Vec::with_capacity(frames as usize * PLAY);
        let mut replay_frames = Vec::new();
        let mut see_through = Vec::new();
        // Each kept frame's room cell, picture place and the room the overlay shows; scroll frames wait for the room
        // they scroll into.
        let mut placed: Vec<Placed> = Vec::new();
        let mut scrolling: Vec<usize> = Vec::new();
        // The game mode and the curtain's columns the frame before left in RAM: what a frame is drawn with.
        let mut before = (0u8, 0u8, 0u8);
        // Whether the frame shows a cave: from the first frame drawn in a cave mode to the blank screen of leaving it.
        let mut in_cave = false;
        while player.step(true)? {
            let f = player.frame() - 1;
            if f % 1024 == 0 {
                PROGRESS.store(u64::from(f) << 32 | u64::from(frames), Ordering::Relaxed);
            }
            let ram = player.nes().ram();
            let now = (ram[GAME_MODE], ram[CURTAIN_LEFT], ram[CURTAIN_RIGHT]);
            let (mode, left, right) = std::mem::replace(&mut before, now);
            track = track.after(ram);
            let scroll = ram[GAME_MODE] == SCROLL_MODE;
            if menuing(ram) || (scroll && !keep.scrolls) {
                continue;
            }
            let Some(origin) = play_area_origin(ram, &track) else { continue };
            let pixels = player.nes().pixels().context("the frame was not rendered")?;
            let play = &pixels[PLAY_TOP * SCREEN_W..(PLAY_TOP + PLAY_H) * SCREEN_W];
            let blank = blank_screen(mode, play);
            in_cave = cave_after(in_cave, mode, blank);
            if (!keep.caves && in_cave) || (!keep.blank_screens && blank) {
                continue;
            }
            let at = pictures.len();
            pictures.extend_from_slice(play);
            if let Some((x0, x1)) = curtain(mode, left, right).filter(|_| !keep.curtains) {
                for row in pictures[at..].as_chunks_mut::<SCREEN_W>().0 {
                    row[..x0].fill(CLEAR);
                    row[x1.max(x0)..].fill(CLEAR);
                }
                if (x0, x1) != (0, SCREEN_W) {
                    see_through.push(replay_frames.len() as u32);
                }
            }
            replay_frames.push(f);
            let here = cell(origin.0, origin.1);
            if scroll {
                scrolling.push(placed.len());
                placed.push((here, origin, track.shown));
                continue;
            }
            for &i in &scrolling {
                placed[i].0 = here;
            }
            scrolling.clear();
            placed.push((here, origin, track.shown));
        }
        PROGRESS.store(u64::from(frames) << 32 | u64::from(frames), Ordering::Relaxed);
        let mut by_cell: BTreeMap<(i32, i32), usize> = BTreeMap::new();
        let mut rooms: Vec<Room> = Vec::new();
        for (i, (here, origin, shown)) in placed.into_iter().enumerate() {
            let at = *by_cell.entry(here).or_insert_with(|| {
                rooms.push(Room {
                    level: shown.0,
                    room: shown.1,
                    origin: (here.0 * ROOM_W as i32, here.1 * ROOM_H as i32),
                    frames: Vec::new(),
                });
                rooms.len() - 1
            });
            let room = &mut rooms[at];
            room.frames.push((i as u32, (origin.0 - room.origin.0) as i16, (origin.1 - room.origin.1) as i16));
        }
        pictures.shrink_to_fit();
        Ok(Exploded { pictures, replay_frames, see_through, rooms })
    }

    /// Kept frame `k`'s play area.
    fn picture(&self, k: usize) -> &[u8] {
        &self.pictures[k * PLAY..(k + 1) * PLAY]
    }

    /// Kept frames.
    pub fn frames(&self) -> usize {
        self.replay_frames.len()
    }

    /// Write it to `<base>.bin` (the pictures) and `<base>.json` (the rest, with the `code` and `keep` it was made
    /// with), each whole or not at all; then delete the others in its folder (the same replay's) made by other code or
    /// with the same `keep`: an edit to the code leaves no stale 4 GB file behind.
    fn save(&self, base: &Path, code: &str, keep: &str) -> anyhow::Result<()> {
        let rooms: Vec<serde_json::Value> = self
            .rooms
            .iter()
            .map(|r| json!({"level": r.level, "room": r.room, "origin": [r.origin.0, r.origin.1], "frames": r.frames}))
            .collect();
        let json = json!({"code": code, "keep": keep, "frames": self.frames(), "replay_frames": self.replay_frames,
                          "see_through": self.see_through, "rooms": rooms});
        let dir = base.parent().context("a folder")?;
        std::fs::create_dir_all(dir)?;
        for (ext, bytes) in [("bin", self.pictures.as_slice()), ("json", json.to_string().as_bytes())] {
            let path = base.with_extension(ext);
            let tmp = base.with_extension(format!("{ext}.{}.tmp", std::process::id()));
            std::fs::write(&tmp, bytes).with_context(|| format!("write {}", tmp.display()))?;
            std::fs::rename(&tmp, &path)?;
        }
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().is_none_or(|e| e != "json") || path == base.with_extension("json") {
                continue;
            }
            let other: serde_json::Value =
                std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
            if other["code"] != code || other["keep"] == keep {
                std::fs::remove_file(path.with_extension("bin")).ok();
                std::fs::remove_file(&path)?;
            }
        }
        Ok(())
    }

    /// Read it back from [`Exploded::save`]'s files; None when they are not there or not whole.
    fn load(base: &Path) -> Option<Exploded> {
        let json: serde_json::Value = serde_json::from_slice(&std::fs::read(base.with_extension("json")).ok()?).ok()?;
        let replay_frames: Vec<u32> = serde_json::from_value(json["replay_frames"].clone()).ok()?;
        let see_through: Vec<u32> = serde_json::from_value(json["see_through"].clone()).ok()?;
        let pictures = std::fs::read(base.with_extension("bin")).ok()?;
        let frames = replay_frames.len();
        if pictures.len() != frames * PLAY || see_through.iter().any(|&k| k as usize >= frames) {
            return None;
        }
        let mut rooms = Vec::new();
        for r in json["rooms"].as_array()? {
            let origin: (i32, i32) = serde_json::from_value(r["origin"].clone()).ok()?;
            let frames: Vec<(u32, i16, i16)> = serde_json::from_value(r["frames"].clone()).ok()?;
            if frames.is_empty() || frames.iter().any(|f| f.0 as usize >= replay_frames.len()) {
                return None;
            }
            rooms.push(Room { level: r["level"].as_u64()? as u8, room: r["room"].as_u64()? as u8, origin, frames });
        }
        Some(Exploded { pictures, replay_frames, see_through, rooms })
    }

    /// The first kept frame at or after replay frame `frame` (the end when there is none).
    pub fn kept_from(&self, frame: u32) -> u64 {
        self.replay_frames.partition_point(|&f| f < frame) as u64
    }

    /// The rooms: (level, room, frames in its loop).
    pub fn rooms(&self) -> Vec<(u8, u8, usize)> {
        self.rooms.iter().map(|r| (r.level, r.room, r.frames.len())).collect()
    }

    /// A canvas of `map` with one live render for each of its rooms, `key` naming them (the replay and how it was
    /// exploded); the canvas's frame 0 is kept frame `start`; rooms with a short loop held as `hold` says.
    pub fn canvas(self: &Arc<Exploded>, key: &str, start: u64, map: Map, hold: Option<Hold>) -> anyhow::Result<Canvas> {
        let (mx, my, mw, mh) = map.area();
        let inside = |(x, y): (i32, i32)| (mx..mx + mw as i32).contains(&x) && (my..my + mh as i32).contains(&y);
        let mut canvas = Canvas::new(mw, mh);
        let held = hold.map_or("none".into(), |h| format!("{}-{}", h.under, h.to));
        for (i, room) in self.rooms.iter().enumerate().filter(|(_, r)| inside(r.origin)) {
            let n = room.frames.len() as u64;
            let period = match hold {
                Some(h) if n < u64::from(h.under) => n.max(u64::from(h.to)),
                _ => n,
            };
            let live = RoomLoop { exploded: Arc::clone(self), room: i, start, period, map: (mx, my, mw, mh) };
            let name = format!("room-{}-{:02x}-{}-{}", room.level, room.room, room.origin.0, room.origin.1);
            let key = format!("{key}/start-{start}/{map:?}/hold-{held}/{name}");
            canvas.add(Item::new(name, Content::Live { key, live: Arc::new(live) }, 0, 0))?;
        }
        Ok(canvas)
    }
}

/// One room of an exploded replay, looping.
#[derive(Debug)]
struct RoomLoop {
    exploded: Arc<Exploded>,
    room: usize,
    /// The kept frame the render's frame 0 is.
    start: u64,
    /// Frames in its loop: its own, then its last held (`Hold`).
    period: u64,
    /// The map it is drawn on: its top-left in the world, and its size.
    map: (i32, i32, u32, u32),
}

impl RoomLoop {
    /// The kept frame (and the picture's offset from the room) the room shows at render frame `t`: its loop set so
    /// that the first frame of its first visit shows when the replay reaches it, its last frame held to the end of
    /// its period.
    fn frame(&self, t: u64) -> (u32, i16, i16) {
        let room = &self.exploded.rooms[self.room];
        let first = i64::from(room.frames[0].0);
        let at = (t as i64 + self.start as i64 - first).rem_euclid(self.period as i64) as usize;
        room.frames[at.min(room.frames.len() - 1)]
    }

    /// Where the room is on its map.
    fn origin(&self) -> (i32, i32) {
        let (x, y) = self.exploded.rooms[self.room].origin;
        (x - self.map.0, y - self.map.1)
    }
}

impl Live for RoomLoop {
    fn size(&self) -> (u32, u32) {
        (self.map.2, self.map.3)
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        let (kept, dx, dy) = self.frame(t);
        let (x, y) = self.origin();
        let indices = self.exploded.picture(kept as usize);
        let mut image = Image::new(SCREEN_W as u32, PLAY_H as u32);
        for (out, &index) in image.rgba.as_chunks_mut::<4>().0.iter_mut().zip(indices.iter()) {
            *out = if index == CLEAR {
                [0; 4]
            } else {
                let [r, g, b] = PALETTE[usize::from(index & 0x3F)];
                [r, g, b, 255]
            };
        }
        Ok(Some(LiveFrame { image: Arc::new(image), x: x + i32::from(dx), y: y + i32::from(dy) }))
    }

    fn place(&self, t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
        let (_, dx, dy) = self.frame(t);
        let (x, y) = self.origin();
        Ok(Some((x + i32::from(dx), y + i32::from(dy), SCREEN_W as u32, PLAY_H as u32)))
    }

    fn in_order(&self) -> bool {
        false
    }

    /// A play area is the game's picture, every pixel drawn, but where a curtain left out made it see-through.
    fn opaque(&self, t: u64) -> bool {
        self.exploded.see_through.binary_search(&self.frame(t).0).is_err()
    }
}

/// Explosions alive in this process, by replay SHA-1 and what they keep: one scene's two maps, or a scene built again,
/// share one.
static MADE: Mutex<BTreeMap<(String, Keep), Weak<Exploded>>> = Mutex::new(BTreeMap::new());
/// Held while an explosion is made, so that two asking for one make it once.
static MAKING: Mutex<()> = Mutex::new(());

/// The replay (the file's `bytes`) exploded, made once while anything holds it, and kept under `dir` (when given) as
/// `<replay SHA-1>/<key>.bin` and `.json`, read back instead of played again; and the key of the canvas's items (the
/// replay's SHA-1 and how it was exploded).
pub fn exploded(
    rom: Arc<Rom>,
    bytes: Vec<u8>,
    keep: Keep,
    dir: Option<&Path>,
) -> anyhow::Result<(Arc<Exploded>, String)> {
    let sha1 = sha1_smol::Sha1::from(&bytes).digest().to_string();
    let Keep { scrolls, caves, curtains, blank_screens } = keep;
    let kept = format!("scrolls-{scrolls}-caves-{caves}-curtains-{curtains}-blank-screens-{blank_screens}");
    let name = format!("{sha1}/explode/{kept}");
    // What makes the pictures: this code and the game's program.
    let mut made_by = sha1_smol::Sha1::from(SOURCES.concat());
    made_by.update(rom.prg());
    let code = made_by.digest().to_string();
    let file = json!({"kind": "explode", "code": code, "keep": kept});
    let file_key = sha1_smol::Sha1::from(file.to_string().as_bytes()).digest().to_string();
    let base = dir.map(|d| d.join(&sha1).join(file_key));
    let key = (sha1, keep);
    let _making = MAKING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(made) = MADE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key).and_then(Weak::upgrade)
    {
        return Ok((made, name));
    }
    let made = match base.as_deref().and_then(Exploded::load) {
        Some(kept) => Arc::new(kept),
        None => {
            let made = Exploded::new(rom, bytes, keep)?;
            if let Some(base) = &base {
                made.save(base, &code, &kept)?;
            }
            Arc::new(made)
        }
    };
    let mut all = MADE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    all.retain(|_, weak| weak.strong_count() > 0);
    all.insert(key, Arc::downgrade(&made));
    Ok((made, name))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three rooms: A for kept frames 0-9 and 20-24, B for 10-19, C (a dungeon room) for 25-29 (as if the game went
    /// A, B, A, C).
    fn exploded() -> Arc<Exploded> {
        let mut rooms = vec![
            Room { level: 0, room: 0, origin: (0, 0), frames: Vec::new() },
            Room { level: 0, room: 1, origin: (256, 0), frames: Vec::new() },
            Room { level: 1, room: 0x13, origin: (768, world::DUNGEONS.1 as i32 + 176), frames: Vec::new() },
        ];
        for k in 0..30u32 {
            let r = match k {
                10..20 => 1,
                25.. => 2,
                _ => 0,
            };
            rooms[r].frames.push((k, 0, 0));
        }
        let mut pictures: Vec<u8> = (0..30u8).flat_map(|k| [k; PLAY]).collect();
        // Kept frame 14 (in B) half behind a curtain: its left half see-through.
        for row in pictures[14 * PLAY..15 * PLAY].as_chunks_mut::<SCREEN_W>().0 {
            row[..128].fill(CLEAR);
        }
        Arc::new(Exploded { pictures, replay_frames: (100..130).collect(), see_through: vec![14], rooms })
    }

    /// Room `room` on the world's map, looping its own frames.
    fn looping(e: &Arc<Exploded>, room: usize, start: u64) -> RoomLoop {
        let period = e.rooms[room].frames.len() as u64;
        RoomLoop { exploded: Arc::clone(e), room, start, period, map: Map::World.area() }
    }

    #[test]
    fn following_link_plays_each_room_from_its_first_visit() {
        let e = exploded();
        let loop_of = |room, start| looping(&e, room, start);
        let (a, b, c) = (loop_of(0, 0), loop_of(1, 0), loop_of(2, 0));
        // Where the game is, its room shows that very frame on the first visit.
        for t in 0..20 {
            let room = if t < 10 { &a } else { &b };
            assert_eq!(room.frame(t).0, t as u32, "frame {t}");
        }
        assert_eq!(c.frame(25).0, 25);
        // A's loop: its first visit, then its second, round again.
        let a_loop: Vec<u32> = (0..32).map(|t| a.frame(t).0).collect();
        assert_eq!(&a_loop[..15], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 20, 21, 22, 23, 24]);
        assert_eq!(&a_loop[15..17], &[0, 1]);
        // Before its first visit a room is already looping, the frames leading to its first.
        assert_eq!(b.frame(9).0, 19);
        // A later start (kept frame 12): the scene's frame 0 is kept frame 12, in B.
        assert_eq!(loop_of(1, 12).frame(0).0, 12);
        assert_eq!(e.kept_from(115), 15);
    }

    #[test]
    fn a_room_is_drawn_from_its_frames_and_only_where_it_is() {
        let e = exploded();
        let b = looping(&e, 1, 0);
        let frame = b.at(13).unwrap().unwrap();
        assert_eq!((frame.x, frame.y), (256, 0));
        let [r, g, bl] = PALETTE[13];
        assert_eq!(frame.image.pixel(5, 5), [r, g, bl, 255]);
        assert_eq!(b.place(13).unwrap(), Some((256, 0, 256, 176)));
        assert!(!b.in_order());
        assert!(b.opaque(13));
        // Behind the curtain: see-through, and the room hides nothing then.
        let frame = b.at(14).unwrap().unwrap();
        assert_eq!((frame.image.pixel(5, 5), frame.image.pixel(200, 5)[3]), ([0; 4], 255));
        assert!(!b.opaque(14));
    }

    /// A short room holds its last frame to the length asked for; its first visit still lines up.
    #[test]
    fn a_short_room_holds_its_last_frame() {
        let e = exploded();
        let canvas = e.canvas("k", 0, Map::World, Some(Hold { under: 8, to: 12 })).unwrap();
        assert_eq!(canvas.items.len(), 3);
        // C has 5 frames (kept 25-29): held to 12; A (15) and B (10) are not under 8 and loop as they are.
        let c = RoomLoop { exploded: Arc::clone(&e), room: 2, start: 0, period: 12, map: Map::World.area() };
        let shown: Vec<u32> = (25..39).map(|t| c.frame(t).0).collect();
        assert_eq!(shown, [25, 26, 27, 28, 29, 29, 29, 29, 29, 29, 29, 29, 25, 26]);
    }

    /// A map's canvas holds its rooms only, placed from its top-left.
    #[test]
    fn a_map_holds_its_rooms_from_its_top_left() {
        let e = exploded();
        let overworld = e.canvas("k", 0, Map::Overworld, None).unwrap();
        assert_eq!((overworld.width, overworld.height, overworld.items.len()), (4096, 1408, 2));
        let dungeons = e.canvas("k", 0, Map::Dungeons, None).unwrap();
        assert_eq!((dungeons.width, dungeons.height, dungeons.items.len()), (8192, 1408, 1));
        let c = RoomLoop { exploded: e, room: 2, start: 0, period: 5, map: Map::Dungeons.area() };
        assert_eq!(c.place(25).unwrap(), Some((768, 176, 256, 176)));
    }

    /// Going into a cave, playing in it and leaving it, as on 2.0.1.2's run (the mode each frame is drawn with).
    #[test]
    fn a_cave_lasts_until_the_blank_screen_of_leaving_it() {
        let frames = [
            (0x10, false),
            (0x0B, false),
            (0x0B, true),
            (0x0B, false),
            (0x0A, false),
            (0x0A, false),
            (0x0A, true),
            (0x0A, true),
            (0x0A, false),
            (0x04, false),
        ];
        let mut was = false;
        let shown: Vec<bool> = frames
            .iter()
            .map(|&(mode, blank)| {
                was = cave_after(was, mode, blank);
                was
            })
            .collect();
        assert_eq!(shown, [false, true, true, true, true, true, false, false, false, false]);
        assert!(!cave_after(false, 0x0A, false), "leaving a cellar is no cave");
    }

    #[test]
    fn only_a_single_colour_in_a_cave_or_cellar_change_is_a_blank_screen() {
        let blank = [0x0Fu8; PLAY];
        let mut drawn = blank;
        drawn[PLAY / 2] = 0x30;
        assert!(blank_screen(0x0B, &blank) && blank_screen(0x0A, &blank) && blank_screen(0x09, &blank));
        assert!(!blank_screen(0x0B, &drawn), "a cave being drawn");
        assert!(!blank_screen(0x05, &blank), "play is never taken for one");
    }

    #[test]
    fn an_explosion_reads_back_as_it_was_kept_and_replaces_stale_ones() {
        let e = exploded();
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join("x").join(name);
        e.save(&at("old-code"), "old", "a").unwrap();
        e.save(&at("other-keep"), "new", "b").unwrap();
        e.save(&at("same-keep"), "new", "a").unwrap();
        e.save(&at("key"), "new", "a").unwrap();
        let mut left: Vec<String> = std::fs::read_dir(dir.path().join("x"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        let want = ["key.bin", "key.json", "other-keep.bin", "other-keep.json"];
        assert_eq!(left, want, "other code's and the old copy go");
        let base = at("key");
        let back = Exploded::load(&base).unwrap();
        assert!(back.pictures == e.pictures && back.replay_frames == e.replay_frames);
        assert_eq!(back.see_through, e.see_through);
        assert_eq!(back.rooms(), e.rooms());
        assert_eq!(back.rooms[2].frames, e.rooms[2].frames);
        std::fs::write(base.with_extension("bin"), [0u8; 10]).unwrap();
        assert!(Exploded::load(&base).is_none(), "a cut file is not read back");
    }

    /// What the curtain leaves of the room, as measured on 2.0.1.2's run (a frame is drawn with what the frame before
    /// left in RAM).
    #[test]
    fn the_curtain_shows_the_columns_it_has_drawn() {
        assert_eq!(curtain(2, 0, 0), Some((0, 0)), "loading: nothing yet");
        assert_eq!(curtain(3, 0, 0), Some((0, 0)), "before the columns are set");
        assert_eq!(curtain(3, 0x10, 0x11), Some((0, 0)), "the first pair is not drawn yet");
        assert_eq!(curtain(3, 0x0F, 0x12), Some((120, 136)), "tile columns 15 and 16");
        assert_eq!(curtain(3, 0x01, 0x20), Some((8, 248)), "the last frame: the edge columns still black");
        assert_eq!(curtain(4, 0x00, 0x21), None);
        assert_eq!(curtain(5, 0x0F, 0x12), None);
    }
}

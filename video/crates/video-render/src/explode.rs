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

/// A replay exploded: every kept frame's picture, and the rooms they are drawn in.
#[derive(Debug)]
pub struct Exploded {
    /// The kept frames' play areas, NES colour indices, one after another in the replay's order.
    pictures: Vec<u8>,
    /// The replay frame of each kept frame.
    replay_frames: Vec<u32>,
    rooms: Vec<Room>,
}

/// What an explosion on disk is: bump it when what [`Exploded::new`] keeps changes for the same replay.
pub const EXPLODE_VERSION: u32 = 1;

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
    /// Play the replay once and explode it; `scrolls`: keep the room scrolls (the menuing is always left out).
    pub fn new(rom: Arc<Rom>, bytes: Vec<u8>, scrolls: bool) -> anyhow::Result<Exploded> {
        let replay = Replay::parse(bytes).context("read the replay")?;
        let frames = replay.frames();
        let mut player = Player::open(rom, replay, &|name| {
            Err(std::io::Error::other(format!("the replay starts from state file {name}, which videos do not read")))
        })
        .context("play the replay")?;
        let mut track = Track::default();
        let mut pictures = Vec::with_capacity(frames as usize * PLAY);
        let mut replay_frames = Vec::new();
        // Each kept frame's room cell, picture place and the room the overlay shows; scroll frames wait for the room
        // they scroll into.
        let mut placed: Vec<Placed> = Vec::new();
        let mut scrolling: Vec<usize> = Vec::new();
        while player.step(true)? {
            let f = player.frame() - 1;
            if f % 1024 == 0 {
                PROGRESS.store(u64::from(f) << 32 | u64::from(frames), Ordering::Relaxed);
            }
            let ram = player.nes().ram();
            track = track.after(ram);
            let scroll = ram[0x12] == SCROLL_MODE;
            if menuing(ram) || (scroll && !scrolls) {
                continue;
            }
            let Some(origin) = play_area_origin(ram, &track) else { continue };
            let pixels = player.nes().pixels().context("the frame was not rendered")?;
            pictures.extend_from_slice(&pixels[PLAY_TOP * SCREEN_W..(PLAY_TOP + PLAY_H) * SCREEN_W]);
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
        Ok(Exploded { pictures, replay_frames, rooms })
    }

    /// Kept frame `k`'s play area.
    fn picture(&self, k: usize) -> &[u8] {
        &self.pictures[k * PLAY..(k + 1) * PLAY]
    }

    /// Kept frames.
    pub fn frames(&self) -> usize {
        self.replay_frames.len()
    }

    /// Write it to `<base>.bin` (the pictures) and `<base>.json` (the rest), each whole or not at all.
    fn save(&self, base: &Path) -> anyhow::Result<()> {
        let rooms: Vec<serde_json::Value> = self
            .rooms
            .iter()
            .map(|r| json!({"level": r.level, "room": r.room, "origin": [r.origin.0, r.origin.1], "frames": r.frames}))
            .collect();
        let json = json!({"version": EXPLODE_VERSION, "frames": self.frames(), "replay_frames": self.replay_frames,
                          "rooms": rooms});
        std::fs::create_dir_all(base.parent().context("a folder")?)?;
        for (ext, bytes) in [("bin", self.pictures.as_slice()), ("json", json.to_string().as_bytes())] {
            let path = base.with_extension(ext);
            let tmp = base.with_extension(format!("{ext}.{}.tmp", std::process::id()));
            std::fs::write(&tmp, bytes).with_context(|| format!("write {}", tmp.display()))?;
            std::fs::rename(&tmp, &path)?;
        }
        Ok(())
    }

    /// Read it back from [`Exploded::save`]'s files; None when they are not there or not whole.
    fn load(base: &Path) -> Option<Exploded> {
        let json: serde_json::Value = serde_json::from_slice(&std::fs::read(base.with_extension("json")).ok()?).ok()?;
        if json["version"] != EXPLODE_VERSION {
            return None;
        }
        let replay_frames: Vec<u32> = serde_json::from_value(json["replay_frames"].clone()).ok()?;
        let pictures = std::fs::read(base.with_extension("bin")).ok()?;
        if pictures.len() != replay_frames.len() * PLAY {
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
        Some(Exploded { pictures, replay_frames, rooms })
    }

    /// The first kept frame at or after replay frame `frame` (the end when there is none).
    pub fn kept_from(&self, frame: u32) -> u64 {
        self.replay_frames.partition_point(|&f| f < frame) as u64
    }

    /// The rooms: (level, room, frames in its loop).
    pub fn rooms(&self) -> Vec<(u8, u8, usize)> {
        self.rooms.iter().map(|r| (r.level, r.room, r.frames.len())).collect()
    }

    /// A canvas the world's size with one live render a room, `key` naming them (the replay and how it was
    /// exploded); the canvas's frame 0 is kept frame `start`.
    pub fn canvas(self: &Arc<Exploded>, key: &str, start: u64) -> anyhow::Result<Canvas> {
        let mut canvas = Canvas::new(world::WIDTH, world::HEIGHT);
        for (i, room) in self.rooms.iter().enumerate() {
            let live = RoomLoop { exploded: Arc::clone(self), room: i, start };
            let name = format!("room-{}-{:02x}-{}-{}", room.level, room.room, room.origin.0, room.origin.1);
            let content = Content::Live { key: format!("{key}/start-{start}/{name}"), live: Arc::new(live) };
            canvas.add(Item::new(name, content, 0, 0))?;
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
}

impl RoomLoop {
    /// The kept frame (and the picture's offset from the room) the room shows at render frame `t`: its loop set so
    /// that the first frame of its first visit shows when the replay reaches it.
    fn frame(&self, t: u64) -> (u32, i16, i16) {
        let room = &self.exploded.rooms[self.room];
        let first = i64::from(room.frames[0].0);
        let n = room.frames.len() as i64;
        room.frames[(t as i64 + self.start as i64 - first).rem_euclid(n) as usize]
    }
}

impl Live for RoomLoop {
    fn size(&self) -> (u32, u32) {
        (world::WIDTH, world::HEIGHT)
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        let (kept, dx, dy) = self.frame(t);
        let (x, y) = self.exploded.rooms[self.room].origin;
        let indices = self.exploded.picture(kept as usize);
        let mut image = Image::new(SCREEN_W as u32, PLAY_H as u32);
        for (out, &index) in image.rgba.as_chunks_mut::<4>().0.iter_mut().zip(indices.iter()) {
            let [r, g, b] = PALETTE[usize::from(index & 0x3F)];
            *out = [r, g, b, 255];
        }
        Ok(Some(LiveFrame { image: Arc::new(image), x: x + i32::from(dx), y: y + i32::from(dy) }))
    }

    fn place(&self, t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
        let (_, dx, dy) = self.frame(t);
        let (x, y) = self.exploded.rooms[self.room].origin;
        Ok(Some((x + i32::from(dx), y + i32::from(dy), SCREEN_W as u32, PLAY_H as u32)))
    }

    fn in_order(&self) -> bool {
        false
    }

    /// A play area is the game's picture: every pixel drawn.
    fn opaque(&self) -> bool {
        true
    }
}

/// Explosions alive in this process, by replay SHA-1 and whether scrolls are kept: one scene's two maps, or a scene
/// built again, share one.
static MADE: Mutex<BTreeMap<(String, bool), Weak<Exploded>>> = Mutex::new(BTreeMap::new());
/// Held while an explosion is made, so that two asking for one make it once.
static MAKING: Mutex<()> = Mutex::new(());

/// The replay (the file's `bytes`) exploded, made once while anything holds it, and kept under `dir` (when given) as
/// `<replay SHA-1>/<key>.bin` and `.json`, read back instead of played again; and the key of the canvas's items (the
/// replay's SHA-1 and how it was exploded).
pub fn exploded(
    rom: Arc<Rom>,
    bytes: Vec<u8>,
    scrolls: bool,
    dir: Option<&Path>,
) -> anyhow::Result<(Arc<Exploded>, String)> {
    let sha1 = sha1_smol::Sha1::from(&bytes).digest().to_string();
    let name = format!("{sha1}/explode/scrolls-{scrolls}");
    let prg_sha1 = sha1_smol::Sha1::from(rom.prg()).digest().to_string();
    let file = json!({"kind": "explode", "version": EXPLODE_VERSION, "prg_sha1": prg_sha1, "scrolls": scrolls});
    let file_key = sha1_smol::Sha1::from(file.to_string().as_bytes()).digest().to_string();
    let base = dir.map(|d| d.join(&sha1).join(file_key));
    let key = (sha1, scrolls);
    let _making = MAKING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(made) = MADE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key).and_then(Weak::upgrade)
    {
        return Ok((made, name));
    }
    let made = match base.as_deref().and_then(Exploded::load) {
        Some(kept) => Arc::new(kept),
        None => {
            let made = Exploded::new(rom, bytes, scrolls)?;
            if let Some(base) = &base {
                made.save(base)?;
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

    /// Three rooms: A for kept frames 0-9 and 20-24, B for 10-19, C for 25-29 (as if the game went A, B, A, C).
    fn exploded() -> Arc<Exploded> {
        let mut rooms = vec![
            Room { level: 0, room: 0, origin: (0, 0), frames: Vec::new() },
            Room { level: 0, room: 1, origin: (256, 0), frames: Vec::new() },
            Room { level: 0, room: 2, origin: (512, 0), frames: Vec::new() },
        ];
        for k in 0..30u32 {
            let r = match k {
                10..20 => 1,
                25.. => 2,
                _ => 0,
            };
            rooms[r].frames.push((k, 0, 0));
        }
        let pictures = (0..30u8).flat_map(|k| [k; PLAY]).collect();
        Arc::new(Exploded { pictures, replay_frames: (100..130).collect(), rooms })
    }

    #[test]
    fn following_link_plays_each_room_from_its_first_visit() {
        let e = exploded();
        let loop_of = |room, start| RoomLoop { exploded: Arc::clone(&e), room, start };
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
        let b = RoomLoop { exploded: e, room: 1, start: 0 };
        let frame = b.at(13).unwrap().unwrap();
        assert_eq!((frame.x, frame.y), (256, 0));
        let [r, g, bl] = PALETTE[13];
        assert_eq!(frame.image.pixel(5, 5), [r, g, bl, 255]);
        assert_eq!(b.place(13).unwrap(), Some((256, 0, 256, 176)));
        assert!(!b.in_order());
    }

    #[test]
    fn an_explosion_reads_back_as_it_was_kept() {
        let e = exploded();
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("x").join("key");
        e.save(&base).unwrap();
        let back = Exploded::load(&base).unwrap();
        assert!(back.pictures == e.pictures && back.replay_frames == e.replay_frames);
        assert_eq!(back.rooms(), e.rooms());
        assert_eq!(back.rooms[2].frames, e.rooms[2].frames);
        std::fs::write(base.with_extension("bin"), [0u8; 10]).unwrap();
        assert!(Exploded::load(&base).is_none(), "a cut file is not read back");
    }
}

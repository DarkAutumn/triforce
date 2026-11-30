//! A run's rooms as it left them (`video/DESIGN.md` "Following a run"; the owner, Nov 30: a bombed wall's hole is
//! gone and the monsters back once the room is scrolled away from, so "hold the last frame of the previous room"):
//! each room the run leaves keeps its last picture, the room as it stood, drawn where the room is in the world, under
//! the run's own picture and over the maps and their monsters, until the run leaves that room again (then its new
//! last picture). The room a run ends in is held from its end.
//!
//! A room's last picture is the last frame of its visit (`visits::Visit`) that shows it at rest
//! ([`crate::visits::AT_REST`]: played in or walked out of, not scrolling, not a cave or a cellar) at its place: the
//! frame before the scroll, the stairs or the cave takes the run away. The pictures (the play area, 256 x 176, as
//! colour indices) are rendered once and kept, one file a frame (`<dir>/<replay SHA-1>/held-<code>/<frame>.bin`).

use crate::canvas::{Canvas, Content, Item};
use crate::visits::{AT_REST, INDEX_CODE, ReplayIndex};
use crate::{Image, ROOM_H, ROOM_W, Render, room_name, world};
use anyhow::Context;
use replay::{Player, Replay};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use zcore::Rom;
use zcore::machine::PALETTE;

/// The play area's first screen row, and the screen's width.
const PLAY_TOP: usize = 64;
const SCREEN_W: usize = 256;

/// What a kept picture comes from: this file, the replay render's (how a frame is played and drawn) and the index's.
static HELD_CODE: LazyLock<String> = LazyLock::new(|| {
    let sources = [include_str!("held.rs"), include_str!("replays.rs"), INDEX_CODE.as_str()];
    sha1_smol::Sha1::from(sources.concat()).digest().to_string()
});

/// A room as the run left it: the replay frame of its last picture, the room and its place in the world, and the
/// render frames it is held (`from`, until `to`: the run leaving it again; `u64::MAX`: to the end).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Left {
    pub frame: u32,
    pub level: u8,
    pub room: u8,
    pub x: i32,
    pub y: i32,
    pub from: u64,
    pub to: u64,
}

/// The rooms a run showing replay frames `shown` (increasing: a render's timeline), entering at render frame `delay`,
/// leaves: for each visit it shows part of, the last frame from its first shown to its last shown that has the room
/// at rest (frames between shown ones count: a fast stretch leaves its rooms as they were), held from the first
/// render frame showing a later replay frame (after the run's last frame: from its end) until the room's next hold.
pub fn rooms_left(index: &ReplayIndex, shown: &[u32], delay: u64) -> Vec<Left> {
    let (Some(&first), Some(&last)) = (shown.first(), shown.last()) else { return Vec::new() };
    let mut left: Vec<Left> = Vec::new();
    for v in &index.visits {
        let (lo, hi) = (v.start.max(first), v.end.min(last + 1));
        let origin = world::room_origin(v.level, v.room);
        let at_rest = |&f: &u32| {
            index.flags[f as usize] & AT_REST != 0
                && index.picture[f as usize].map(|(x, y)| (i32::from(x), i32::from(y))) == Some(origin)
        };
        let Some(frame) = (lo..hi).rev().find(at_rest) else { continue };
        let from = delay + shown.partition_point(|&s| s <= frame) as u64;
        left.push(Left { frame, level: v.level, room: v.room, x: origin.0, y: origin.1, from, to: u64::MAX });
    }
    for i in 0..left.len() {
        let (room, from) = ((left[i].level, left[i].room), left[i].from);
        if let Some(next) = left[i + 1..].iter().find(|l| (l.level, l.room) == room && l.from > from) {
            left[i].to = next.from;
        }
    }
    // A hold replaced on the frame it starts is never seen.
    left.retain(|l| l.from < l.to);
    left
}

/// The play areas (256 x 176 colour indices) of replay frames `frames`, from the files kept under `dir`, those
/// missing rendered (each from the replay's nearest recorded state before it, side by side) and kept.
pub fn pictures(rom: Arc<Rom>, bytes: &[u8], frames: &[u32], dir: &Path) -> anyhow::Result<BTreeMap<u32, Vec<u8>>> {
    let sha1 = sha1_smol::Sha1::from(bytes).digest().to_string();
    let kept = dir.join(&sha1).join(format!("held-{}", &HELD_CODE[..16]));
    let size = SCREEN_W * (240 - PLAY_TOP);
    let mut out = BTreeMap::new();
    let mut missing = Vec::new();
    for &f in frames {
        match std::fs::read(kept.join(format!("{f}.bin"))) {
            Ok(raw) if raw.len() == size => {
                out.insert(f, raw);
            }
            _ => missing.push(f),
        }
    }
    missing.sort_unstable();
    missing.dedup();
    if missing.is_empty() {
        return Ok(out);
    }
    let replay = Replay::parse(bytes.to_vec()).context("read the replay")?;
    let starts = crate::visits::part_starts(&replay);
    // The frames to render, by the recorded state each is played from.
    let mut parts: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for f in missing {
        let from = starts[starts.partition_point(|&s| s <= f) - 1];
        parts.entry(from).or_default().push(f);
    }
    let parts: Vec<(u32, Vec<u32>)> = parts.into_iter().collect();
    let next = AtomicUsize::new(0);
    let made = Mutex::new(Vec::new());
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(parts.len());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                while let Some((from, wanted)) = parts.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let drawn = render_part(Arc::clone(&rom), bytes, *from, wanted);
                    let failed = drawn.is_err();
                    made.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(drawn);
                    if failed {
                        next.store(parts.len(), Ordering::Relaxed);
                        return;
                    }
                }
            });
        }
    });
    std::fs::create_dir_all(&kept)?;
    for drawn in made.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
        for (f, picture) in drawn? {
            let path = kept.join(format!("{f}.bin"));
            let tmp = path.with_extension(format!("bin.{}.tmp", std::process::id()));
            std::fs::write(&tmp, &picture)?;
            std::fs::rename(&tmp, &path)?;
            out.insert(f, picture);
        }
    }
    Ok(out)
}

/// The play areas of `wanted` (increasing), played from the replay's state at `from`.
fn render_part(rom: Arc<Rom>, bytes: &[u8], from: u32, wanted: &[u32]) -> anyhow::Result<Vec<(u32, Vec<u8>)>> {
    let replay = Replay::parse(bytes.to_vec()).context("read the replay")?;
    let mut player = Player::open(rom, replay, &|name| {
        Err(std::io::Error::other(format!("the replay starts from state file {name}, which videos do not read")))
    })
    .context("play the replay")?;
    player.seek(from).with_context(|| format!("seek to frame {from}"))?;
    let mut out = Vec::with_capacity(wanted.len());
    for &f in wanted {
        while player.frame() < f {
            anyhow::ensure!(player.step(false)?, "the replay ends at frame {}, before {f}", player.frame());
        }
        anyhow::ensure!(player.step(true)?, "the replay ends at frame {f}");
        let pixels = player.nes().pixels().context("the frame was not rendered")?;
        out.push((f, pixels[PLAY_TOP * SCREEN_W..].to_vec()));
    }
    Ok(out)
}

/// The rooms a run leaves (`rooms_left`), each as it left it, held on the world's canvas (`crate::world`) for its
/// render frames (`Item::during`); the replay is the file's `bytes`, its index `index`, the run showing replay frames
/// `shown` from render frame `delay`. Pictures kept under `dir` (`pictures`).
pub fn canvas(
    rom: Arc<Rom>,
    bytes: &[u8],
    index: &ReplayIndex,
    shown: &[u32],
    delay: u64,
    dir: &Path,
) -> anyhow::Result<Canvas> {
    let left = rooms_left(index, shown, delay);
    let frames: Vec<u32> = left.iter().map(|l| l.frame).collect();
    let pictures = pictures(rom, bytes, &frames, dir)?;
    let sha1 = sha1_smol::Sha1::from(bytes).digest().to_string();
    let mut renders: BTreeMap<u32, Arc<Render>> = BTreeMap::new();
    let mut canvas = Canvas::new(world::WIDTH, world::HEIGHT);
    for (n, l) in left.iter().enumerate() {
        let render = renders.entry(l.frame).or_insert_with(|| {
            let mut image = Image::new(ROOM_W, ROOM_H);
            for (px, &i) in image.rgba.as_chunks_mut::<4>().0.iter_mut().zip(&pictures[&l.frame]) {
                let [r, g, b] = PALETTE[usize::from(i & 0x3F)];
                *px = [r, g, b, 255];
            }
            Arc::new(Render { image, rooms: Vec::new() })
        });
        let key = format!("held/{sha1}/{}/{}", &HELD_CODE[..16], l.frame);
        let content = Content::Render { key, render: Arc::clone(render) };
        let mut item = Item::new(format!("left-{n}-{}", room_name(l.level, l.room)), content, l.x, l.y);
        item.during = Some((l.from, l.to));
        canvas.add(item)?;
    }
    Ok(canvas)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visits::Visit;

    /// A room left and come back to: 3x4c (frames 0-9, at rest 2-6), 3x4d (10-19, at rest 12-15), 3x4c again
    /// (20-29, at rest 22-27).
    fn index() -> ReplayIndex {
        let (c, d) = (world::room_origin(3, 0x4C), world::room_origin(3, 0x4D));
        let at = |(x, y): (i32, i32)| Some((x as i16, y as i16));
        let mut flags = vec![0; 30];
        let mut picture = vec![None; 30];
        for (range, origin) in [(2..7, c), (12..16, d), (22..28, c)] {
            for f in range {
                flags[f] = AT_REST;
                picture[f] = at(origin);
            }
        }
        // A scroll's picture slides (not at rest); a cave's is over its room, not at rest.
        picture[8] = at((c.0 + 100, c.1));
        picture[17] = at(d);
        let visit = |room, start, end| Visit { level: 3, room, start, end, monsters: Vec::new() };
        ReplayIndex {
            flags,
            link: vec![None; 30],
            picture,
            visits: vec![visit(0x4C, 0, 10), visit(0x4D, 10, 20), visit(0x4C, 20, 30)],
        }
    }

    #[test]
    fn a_room_is_held_from_its_last_picture_until_it_is_left_again() {
        let shown: Vec<u32> = (0..30).collect();
        let left = rooms_left(&index(), &shown, 100);
        let held: Vec<(u32, u8, u64, u64)> = left.iter().map(|l| (l.frame, l.room, l.from, l.to)).collect();
        // 3x4c's first stay held from frame 7 until its second stay's hold (28); 3x4d from 16; 3x4c's second stay
        // from its last picture (27: the frames after it are not at rest), the render 100 frames into the scene.
        assert_eq!(held, [(6, 0x4C, 107, 128), (15, 0x4D, 116, u64::MAX), (27, 0x4C, 128, u64::MAX)]);
        assert_eq!((left[0].x, left[0].y), world::room_origin(3, 0x4C));
    }

    #[test]
    fn a_run_holds_only_what_it_shows() {
        // Frames 13 to 23, every other one: 3x4c's first stay is not the run's; its last frame shown is 23, so 3x4c's
        // second stay is held from the run's end (frame 23, the last at rest by then, shown or not).
        let shown: Vec<u32> = (13..25).step_by(2).collect();
        let left = rooms_left(&index(), &shown, 0);
        let held: Vec<(u32, u8, u64, u64)> = left.iter().map(|l| (l.frame, l.room, l.from, l.to)).collect();
        assert_eq!(held, [(15, 0x4D, 2, u64::MAX), (23, 0x4C, 6, u64::MAX)]);
        assert!(rooms_left(&index(), &[], 0).is_empty());
    }
}

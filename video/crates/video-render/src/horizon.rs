//! A horizon: the replay frame a scene's passes over a replay stop at (`video/DESIGN.md` "Ranges"). A scene shown
//! from one place in the run to another (view.py's and render.py's `--range`) needs nothing of the replay past its
//! end, so its index, moments, HUD states and sound are made only that far (the owner, Nov 30: "we shouldn't process
//! the rest of the frames of the replay unless we have to"). A pass made to a horizon is kept as a prefix named for
//! it (`<name>-to<N>.<ext>`); the whole pass (`<name>.<ext>`), or a prefix made further, serves any nearer horizon.

use replay::Replay;
use std::path::{Path, PathBuf};

/// The frames a pass over a replay of `frames` frames reads to `horizon` (None: all of them).
pub fn frames(frames: u32, horizon: Option<u32>) -> u32 {
    horizon.map_or(frames, |h| h.min(frames))
}

/// How many frames the replay of `bytes` has.
pub fn replay_frames(bytes: &[u8]) -> anyhow::Result<u32> {
    use anyhow::Context;
    Ok(Replay::parse(bytes.to_vec()).context("read the replay")?.frames())
}

/// The parts a pass plays side by side, (from, to) replay frames: from each state the replay recorded (and frame 0)
/// to the next, the last to `upto`.
pub fn parts(replay: &Replay, upto: u32) -> Vec<(u32, u32)> {
    let starts: Vec<u32> = crate::visits::part_starts(replay).into_iter().filter(|&s| s < upto).collect();
    let ends = starts.iter().skip(1).copied().chain(std::iter::once(upto));
    starts.iter().copied().zip(ends).collect()
}

/// Where a pass named `name` (a path without its extension) is kept when made to `upto` of a replay's `frames`: the
/// whole pass's file, else a prefix's.
pub fn kept(name: &Path, ext: &str, upto: u32, frames: u32) -> PathBuf {
    if upto >= frames { with(name, ext, None) } else { with(name, ext, Some(upto)) }
}

/// The kept file that serves a pass named `name` to `upto` of a replay's `frames`, and how far it reaches: the whole
/// pass's, else the nearest prefix made to `upto` or further.
pub fn find(name: &Path, ext: &str, upto: u32, frames: u32) -> Option<(PathBuf, u32)> {
    let whole = with(name, ext, None);
    if whole.is_file() {
        return Some((whole, frames));
    }
    let stem = name.file_name()?.to_str()?;
    let prefix = format!("{stem}-to");
    let suffix = format!(".{ext}");
    std::fs::read_dir(name.parent()?)
        .ok()?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|n| n.strip_prefix(&prefix)?.strip_suffix(&suffix)?.parse::<u32>().ok())
        .filter(|&n| n >= upto)
        .min()
        .map(|n| (with(name, ext, Some(n)), n))
}

fn with(name: &Path, ext: &str, upto: Option<u32>) -> PathBuf {
    let mut file = name.file_name().unwrap_or_default().to_os_string();
    if let Some(n) = upto {
        file.push(format!("-to{n}"));
    }
    file.push(format!(".{ext}"));
    name.with_file_name(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass to a horizon is kept as a prefix; it serves nearer horizons, not further ones; the whole pass serves
    /// every horizon and is preferred.
    #[test]
    fn a_prefix_serves_nearer_horizons_and_the_whole_pass_all() {
        let dir = tempfile::tempdir().unwrap();
        let name = dir.path().join("hud-abc");
        assert_eq!(kept(&name, "bin", 500, 1000), dir.path().join("hud-abc-to500.bin"));
        assert_eq!(kept(&name, "bin", 1000, 1000), dir.path().join("hud-abc.bin"));
        assert_eq!(find(&name, "bin", 10, 1000), None);
        std::fs::write(dir.path().join("hud-abc-to500.bin"), b"").unwrap();
        std::fs::write(dir.path().join("hud-abc-to800.bin"), b"").unwrap();
        assert_eq!(find(&name, "bin", 400, 1000), Some((dir.path().join("hud-abc-to500.bin"), 500)));
        assert_eq!(find(&name, "bin", 600, 1000), Some((dir.path().join("hud-abc-to800.bin"), 800)));
        assert_eq!(find(&name, "bin", 900, 1000), None);
        std::fs::write(dir.path().join("hud-abc.bin"), b"").unwrap();
        assert_eq!(find(&name, "bin", 400, 1000), Some((dir.path().join("hud-abc.bin"), 1000)));
        assert_eq!(frames(1000, Some(2000)), 1000);
        assert_eq!(frames(1000, None), 1000);
    }
}

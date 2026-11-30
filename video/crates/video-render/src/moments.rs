//! A run's moments, read from its replay once and kept (`video/DESIGN.md` "Scenes"): the frame Link is first
//! controllable (a speedrun's timer starts), each level's Triforce piece touched and Zelda touched (its splits, the
//! piece or Zelda touched, not the hearts refilled after), and every room Link comes to play in, its scroll done
//! (`zelda::screen`).

use anyhow::Context;
use replay::{Player, Replay};
use serde_json::json;
use std::path::Path;
use std::sync::Arc;
use zcore::Rom;
use zelda::screen::{Screen, Tracker};

/// The code that decides the moments: kept moments made by other code are not read back.
const SOURCES: [&str; 2] = [include_str!("moments.rs"), zelda::screen::SOURCE];

/// `CurLevel` (asm:CurLevel).
const CUR_LEVEL: usize = 0x10;

/// A run's moments, as replay frames.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Moments {
    /// The first frame past the title and the file menu: the one after Start is pressed on the file to play (a
    /// replay from a state already playing: its first).
    pub started: Option<u32>,
    /// The first frame of play: Link controllable (game mode 5).
    pub controllable: Option<u32>,
    /// Each Triforce piece touched (the first frame of game mode `$12`): its level and frame.
    pub triforces: Vec<(u8, u32)>,
    /// Zelda touched (the first frame of game mode `$13`).
    pub zelda: Option<u32>,
    /// Each room Link comes to play in (an overworld or dungeon room, not a cave or cellar), on the first frame its
    /// picture shows him playing there (game mode 5): after the room's scroll has slid in, a level's curtain has
    /// opened, the stairs' fade: frame, level, room.
    pub rooms: Vec<(u32, u8, u8)>,
}

impl Moments {
    /// Play the replay (the file's `bytes`) once, without drawing, and read its moments.
    pub fn read(rom: Arc<Rom>, bytes: Vec<u8>) -> anyhow::Result<Moments> {
        let replay = Replay::parse(bytes).context("read the replay")?;
        let mut player = Player::open(rom, replay, &|name| {
            Err(std::io::Error::other(format!("the replay starts from state file {name}, which videos do not read")))
        })
        .context("play the replay")?;
        let mut tracker = Tracker::default();
        let mut moments = Moments::default();
        let (mut ending_level, mut room) = (false, None::<(u8, u8)>);
        while player.step(false)? {
            let f = player.frame() - 1;
            let ram = player.nes().ram();
            let frame = tracker.after(ram);
            let left = frame.left;
            if moments.started.is_none() && !matches!(left, Screen::Title | Screen::FileMenu(_)) {
                moments.started = Some(f);
            }
            if moments.controllable.is_none() && matches!(left, Screen::Play(_)) {
                moments.controllable = Some(f);
            }
            let in_end_level = matches!(left, Screen::EndLevel(_));
            if in_end_level && !ending_level {
                moments.triforces.push((ram[CUR_LEVEL], f));
            }
            ending_level = in_end_level;
            if matches!(left, Screen::Ending(_)) && moments.zelda.is_none() {
                moments.zelda = Some(f);
            }
            let playing = matches!(frame.drawn.screen, Screen::Play(_)) && frame.drawn.offset == (0, 0);
            if let Some(place) = frame.drawn.place.filter(|p| p.under.is_none() && playing)
                && room != Some((place.level, place.room))
            {
                room = Some((place.level, place.room));
                moments.rooms.push((f, place.level, place.room));
            }
        }
        Ok(moments)
    }

    /// A level's split (`level` 1-9; `None`: Zelda), when the run took it.
    pub fn split(&self, level: Option<u8>) -> Option<u32> {
        match level {
            Some(l) => self.triforces.iter().find(|(lv, _)| *lv == l).map(|(_, f)| *f),
            None => self.zelda,
        }
    }

    fn to_json(&self) -> serde_json::Value {
        json!({"started": self.started, "controllable": self.controllable, "triforces": self.triforces,
               "zelda": self.zelda, "rooms": self.rooms})
    }

    fn of_json(v: &serde_json::Value) -> Option<Moments> {
        Some(Moments {
            started: serde_json::from_value(v["started"].clone()).ok()?,
            controllable: serde_json::from_value(v["controllable"].clone()).ok()?,
            triforces: serde_json::from_value(v["triforces"].clone()).ok()?,
            zelda: serde_json::from_value(v["zelda"].clone()).ok()?,
            rooms: serde_json::from_value(v["rooms"].clone()).ok()?,
        })
    }
}

/// The replay's moments, kept under `dir` as `<replay SHA-1>/moments-<code>.json` (made the first time, read back
/// after; `code`: a hash of the code that reads them and the ROM's program).
pub fn moments(rom: Arc<Rom>, bytes: Vec<u8>, dir: &Path) -> anyhow::Result<Moments> {
    let sha1 = sha1_smol::Sha1::from(&bytes).digest().to_string();
    let mut code = sha1_smol::Sha1::from(SOURCES.concat());
    code.update(rom.prg());
    let path = dir.join(&sha1).join(format!("moments-{}.json", code.digest()));
    if let Some(kept) = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok())
        && let Some(m) = Moments::of_json(&kept)
    {
        return Ok(m);
    }
    let made = Moments::read(rom, bytes)?;
    std::fs::create_dir_all(path.parent().context("a folder")?)?;
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    std::fs::write(&tmp, made.to_json().to_string())?;
    std::fs::rename(&tmp, &path)?;
    Ok(made)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The corpus's golden run ends the game: Link controllable early, the eight Triforce pieces in the d3first order,
    /// Zelda last, rooms entered all along; and they read back as kept.
    #[test]
    fn the_golden_run_has_its_splits() {
        let Some(rom) = test_rom::bytes() else { return };
        let rom = Rom::from_ines(&rom).unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../corpus/replays/golden-d3first-51-networks.tfreplay");
        let bytes = std::fs::read(path).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let m = moments(Arc::clone(&rom), bytes.clone(), dir.path()).unwrap();
        let levels: Vec<u8> = m.triforces.iter().map(|(l, _)| *l).collect();
        assert_eq!(levels, [3, 4, 1, 2, 5, 7, 6, 8]);
        let start = m.controllable.unwrap();
        // The game started (past the title and the file menu) just after Start was pressed, before Link could move.
        let started = m.started.unwrap() as usize;
        assert!(started < start as usize);
        let inputs = replay::Replay::parse(bytes.clone()).unwrap().inputs().to_vec();
        assert!(inputs[started.saturating_sub(3)..=started].iter().any(|b| b & 0x08 != 0), "Start pressed");
        assert!(m.triforces.iter().all(|(_, f)| *f > start));
        assert!(m.zelda.unwrap() > m.triforces.last().unwrap().1);
        assert!(m.rooms.len() > 200);
        assert_eq!(m.split(Some(5)), Some(m.triforces[4].1));
        assert_eq!(m.split(None), m.zelda);
        assert_eq!(moments(rom, bytes, dir.path()).unwrap(), m, "read back");
    }
}

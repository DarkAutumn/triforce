//! Replays as renders (`video/DESIGN.md` "Replays"): a `TFREPLAY` played on the emulator, frame by frame, as a live
//! render ([`crate::canvas::Live`]) in one of two modes.
//!
//! - **As played** ([`ReplayMode::AsPlayed`]): the whole 256 x 240 screen as the game draws it, status bar and all,
//!   what `play-zelda.py` shows.
//! - **Overlay** ([`ReplayMode::Overlay`]): only the play area (256 x 176, no status bar), drawn in the world
//!   ([`crate::world`]) where the room it shows is: over the overworld or the dungeons the room is replaced by the
//!   game being played, and during a room scroll the play area slides from one room to the next as the screen
//!   does. Never menuing: menu frames are always left out, and the screens that are not a room (the title, the file
//!   select, the level load, the continue screen, the credits) draw nothing.
//!
//! Frames can be left out of the render's timeline ([`Skips`]): the menuing (the item submenu open, opening or
//! closing, or the game paused with Select) and the room scrolls (game mode 7). Frame `t` is then the `t`-th frame
//! kept. The timeline starts at a chosen replay frame. Sound is not rendered yet; when it is, the music must run
//! from the render's first frame on the game's own timeline (frames left out must not make the song jump), the
//! effects lined up with the frames shown.
//!
//! Seeking: the player keeps a mark every [`MARK_EVERY`] replay frames it passes, so going back costs at most that
//! many frames of emulation (about 0.15 s), and a frame further on is reached by playing forward.

use crate::assets::Assets;
use crate::canvas::{Live, LiveFrame};
use crate::visits::{MENUING, ReplayIndex, SCROLLING, Timeline};
use crate::world::{self, room_origin};
use crate::Image;
use anyhow::{Context, bail};
use replay::{Player, PlayerMark, Replay};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use zcore::Rom;
use zcore::machine::PALETTE;

/// Replay frames between two marks.
pub const MARK_EVERY: u32 = 600;

/// How a replay is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayMode {
    AsPlayed,
    Overlay,
}

/// The frames a replay render leaves out of its timeline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Skips {
    /// The menuing ([`menuing`]); always left out of an overlay.
    pub menus: bool,
    /// The room scrolls (game mode 7).
    pub scrolls: bool,
}

impl Skips {
    fn any(self) -> bool {
        self.menus || self.scrolls
    }

    /// Whether the frame just run, which left `ram`, is left out.
    pub fn leaves_out(self, ram: &[u8; 0x800]) -> bool {
        (self.menus && menuing(ram)) || (self.scrolls && ram[ram::GAME_MODE] == SCROLL_MODE)
    }
}

/// NES screen size.
const SCREEN_W: usize = 256;
const SCREEN_H: usize = 240;
/// The play area's first screen row (below the status bar).
const PLAY_TOP: usize = 64;

/// RAM the renders read (`zelda-asm/src/Variables.inc`).
mod ram {
    pub const CUR_LEVEL: usize = 0x10;
    pub const GAME_MODE: usize = 0x12;
    pub const GAME_SUBMODE: usize = 0x13;
    pub const IS_SPRITE0_CHECK_ACTIVE: usize = 0xE3;
    pub const ROOM_ID: usize = 0xEB;
    pub const LINK_DIR: usize = 0x98;
    /// Link's `ObjX`, `ObjY` (object slot 0).
    pub const OBJ_X: usize = 0x70;
    pub const OBJ_Y: usize = 0x84;
    pub const PAUSE_STATE: usize = 0xE0;
    pub const SUBMENU_STATE: usize = 0xE1;
    /// `CurHScroll` and `OddBaseNameTableOverride`: the horizontal room scroll.
    pub const CUR_H_SCROLL: usize = 0xFD;
    pub const ODD_BASE_NAME_TABLE: usize = 0x5F;
    /// `VScrollAddrHi`/`Lo`: the PPU address of the play area's top row during a vertical room scroll.
    pub const V_SCROLL_ADDR_HI: usize = 0x58;
    pub const V_SCROLL_ADDR_LO: usize = 0xE2;
    /// `IsUpdatingMode`: 0 while a mode's init runs, nonzero once it updates.
    pub const IS_UPDATING_MODE: usize = 0x11;
}

/// Game modes that show a room in the play area: unfurl, enter, play, leave, scroll, cellar, leave cellar, cave,
/// shortcut cave, stairs, death, end of level.
const ROOM_MODES: [u8; 12] = [0x03, 0x04, 0x05, 0x06, 0x07, 0x09, 0x0A, 0x0B, 0x0C, 0x10, 0x11, 0x12];
/// Game mode 3, the level's curtain unfurling.
const UNFURL_MODE: u8 = 0x03;
/// Game mode 7: the room scroll.
pub(crate) const SCROLL_MODE: u8 = 0x07;
/// Modes entering a cellar or cave (and leaving one): their init frames still show the room before.
const SUBROOM_MODES: [u8; 4] = [0x09, 0x0A, 0x0B, 0x0C];
/// Game mode $10: the stairs, played in the room Link leaves (the level is already the next one).
const STAIRS_MODE: u8 = 0x10;
/// During a vertical scroll, the line of the row `VScrollAddr` names that the play area's top line shows.
const VSCROLL_SPLIT_LINE: i32 = 5;

/// Whether the frame just run is menuing: the item submenu open (or opening, closing) or the game paused by Select.
pub fn menuing(ram: &[u8; 0x800]) -> bool {
    ram[ram::SUBMENU_STATE] != 0 || ram[ram::PAUSE_STATE] == 1
}

/// What the overlay remembers from frame to frame: the room whose picture the play area last showed settled, the
/// room a scroll in progress started from, the last frame's game mode, and the scroll registers. Replay indexes keep
/// what this reads (`crate::visits`): change what it does, bump `visits::INDEX_VERSION`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Track {
    /// (level, room) last shown settled.
    pub shown: (u8, u8),
    /// (level, room) the current scroll started from (`RoomId` on its first frame; the whirlwind's arrival room
    /// too).
    pub scroll_from: (u8, u8),
    pub mode: u8,
    /// The state the frame's picture was drawn with: what the frame before left in RAM (`OddBaseNameTableOverride`,
    /// `CurHScroll`, `VScrollAddrHi`, `VScrollAddrLo`, `IsSprite0CheckActive`, `GameSubmode`, Link's `ObjX` and
    /// `ObjY`), which the frame's NMI, status-bar split and sprite DMA hand to the PPU. What a frame leaves is the
    /// next frame's picture.
    pub drawn_with: [u8; 8],
    /// The state the frame left.
    pub left: [u8; 8],
}

impl Track {
    /// The track after a frame that left `ram`.
    pub fn after(self, ram: &[u8; 0x800]) -> Track {
        let mode = ram[ram::GAME_MODE];
        let updating = ram[ram::IS_UPDATING_MODE] != 0;
        let here = (ram[ram::CUR_LEVEL], ram[ram::ROOM_ID]);
        let settled = matches!(mode, 0x04 | 0x05 | 0x06 | 0x11 | 0x12)
            || ((SUBROOM_MODES.contains(&mode) || mode == UNFURL_MODE) && updating);
        Track {
            shown: if settled { here } else { self.shown },
            scroll_from: if mode == SCROLL_MODE && self.mode != SCROLL_MODE { here } else { self.scroll_from },
            mode,
            drawn_with: self.left,
            left: [
                ram[ram::ODD_BASE_NAME_TABLE],
                ram[ram::CUR_H_SCROLL],
                ram[ram::V_SCROLL_ADDR_HI],
                ram[ram::V_SCROLL_ADDR_LO],
                ram[ram::IS_SPRITE0_CHECK_ACTIVE],
                ram[ram::GAME_SUBMODE],
                ram[ram::OBJ_X],
                ram[ram::OBJ_Y],
            ],
        }
    }
}

/// Where the play area's top-left is in the world, for the frame just run that left `ram` and `track` (already
/// [`Track::after`] it). None when the play area shows no room (and a level's curtain before it starts to open).
///
/// A horizontal scroll moves the screen over the two name tables side by side: the room left is in name table 0,
/// and the scroll position (`OddBaseNameTableOverride` * 256 + `CurHScroll`) runs 0 -> 256 going right, 508 -> 256
/// going left. A vertical scroll moves the play area's top row (`VScrollAddr`) one tile row at a time through the
/// name tables stacked (table 0 rows 0-29, table 2 rows 30-59): from row 8 (the room left) to 30 going down, from
/// 30 to 8 going up (the room entered). The stairs and the first frames into a cellar or cave still show the room
/// before; a level's curtain shows nothing until it opens. Kept in replay indexes: a change bumps
/// `visits::INDEX_VERSION`.
pub fn play_area_origin(ram: &[u8; 0x800], track: &Track) -> Option<(i32, i32)> {
    let mode = ram[ram::GAME_MODE];
    let updating = ram[ram::IS_UPDATING_MODE] != 0;
    if !ROOM_MODES.contains(&mode) || (mode == UNFURL_MODE && !updating) {
        return None;
    }
    if mode == STAIRS_MODE || (SUBROOM_MODES.contains(&mode) && !updating) {
        return Some(room_origin(track.shown.0, track.shown.1));
    }
    if mode != SCROLL_MODE {
        return Some(room_origin(ram[ram::CUR_LEVEL], ram[ram::ROOM_ID]));
    }
    // The scroll's init (Link walking out through a dungeon's door, a whirlwind setting off) still shows the room
    // left; the split (`Scroll_WaitSprite0AndSplit`) moves the play area only while it is on and the scroll is past
    // its submode 0, as the frame before left them.
    let (x, y) = room_origin(track.scroll_from.0, track.scroll_from.1);
    let [odd, h_scroll, v_hi, v_lo, split, drawn_submode, ..] = track.drawn_with;
    if !updating || split == 0 || drawn_submode == 0 {
        return Some((x, y));
    }
    let dir = ram[ram::LINK_DIR] & 0x0F;
    Some(match dir {
        1 | 2 => {
            let scroll = i32::from(odd & 1) * 256 + i32::from(h_scroll);
            match (scroll, dir) {
                (0, _) => (x, y),
                (_, 1) => (x + scroll, y),
                _ => (x + scroll - 512, y),
            }
        }
        4 | 8 => {
            let addr = usize::from(v_hi) << 8 | usize::from(v_lo);
            if !(0x2000..0x3000).contains(&addr) {
                return Some((x, y));
            }
            // The split writes the address mid-frame (`Scroll_WaitSprite0AndSplit`, cycle-counted after the
            // sprite-0 hit): a `$2xxx` address starts the row at fine Y 2, and the write lands three lines above
            // the play area, whose top line so shows the row's line 5 (measured on the golden run's scrolls).
            let row = (((addr >> 11) & 1) * 30 + ((addr & 0x3FF) >> 5)) as i32;
            let top = y + VSCROLL_SPLIT_LINE;
            if dir == 4 { (x, top + (row - 8) * 8) } else { (x, top + (row - 30) * 8) }
        }
        _ => (x, y),
    })
}

/// The centre of Link's sprite on the screen as the frame just run draws it ([`Track::drawn_with`]): his position
/// the frame before, its top row on screen Y + 1, 16 x 16.
pub fn link_on_screen(track: &Track) -> (i32, i32) {
    let [.., link_x, link_y] = track.drawn_with;
    (i32::from(link_x) + 8, i32::from(link_y) + 1 + 8)
}

/// The centre of Link's sprite in the world for the frame just run that left `ram` and `track` (already
/// [`Track::after`] it): where the overlay puts the frame's picture plus where his sprite is drawn on it; None when
/// the overlay draws nothing.
pub fn link_centre(ram: &[u8; 0x800], track: &Track) -> Option<(i32, i32)> {
    let (x, y) = play_area_origin(ram, track)?;
    let (lx, ly) = link_on_screen(track);
    Some((x + lx, y + ly - PLAY_TOP as i32))
}

/// A frame as drawn: the picture (None: nothing drawn) and Link's centre in the render's area.
type Drawn = (Option<LiveFrame>, Option<(i32, i32)>);

struct Stream {
    player: Player,
    mode: ReplayMode,
    skips: Skips,
    /// The replay frame the render's frame 0 is.
    start: u32,
    /// Render frame -> replay frame, as far as scanned (only when frames are left out).
    kept: Vec<u32>,
    /// The next replay frame to scan for `kept`.
    scanned: u32,
    /// The overlay's track as the player stands now.
    track: Track,
    /// The replay frame whose picture the machine holds, with the track after it ran.
    rendered: Option<(u32, Track)>,
    /// Marks by replay frame, each with the track there.
    marks: BTreeMap<u32, (PlayerMark, Track)>,
    /// The last frame drawn: render frame, picture and Link's centre.
    last: Option<(u64, Drawn)>,
    /// The last `first_drawn` answer: from which render frame, and what.
    first: Option<(u64, Option<u64>)>,
}

impl Stream {
    /// Runs one input frame (rendered or not), keeping a mark where one is due and the track.
    fn step(&mut self, render: bool) -> anyhow::Result<bool> {
        let frame = self.player.frame();
        if frame.is_multiple_of(MARK_EVERY) && !self.marks.contains_key(&frame) {
            self.marks.insert(frame, (self.player.mark(), self.track));
        }
        if !self.player.step(render)? {
            return Ok(false);
        }
        self.track = self.track.after(self.player.nes().ram());
        self.rendered = render.then_some((frame, self.track));
        Ok(true)
    }

    /// Stands the player where `frame` input frames have run.
    fn go_to(&mut self, frame: u32) -> anyhow::Result<()> {
        let here = self.player.frame();
        if frame < here || frame - here > MARK_EVERY {
            let back = self.marks.range(..=frame).next_back().map(|(f, m)| (*f, m.clone()));
            match back {
                Some((at, (mark, track))) if at > here || frame < here => {
                    self.player.restore_mark(&mark);
                    self.track = track;
                    self.rendered = None;
                }
                None if frame < here => {
                    self.player.seek(0)?;
                    self.track = Track::default();
                    self.rendered = None;
                }
                _ => {}
            }
        }
        while self.player.frame() < frame {
            if !self.step(false)? {
                bail!("the replay ends at frame {}", self.player.frame());
            }
        }
        Ok(())
    }

    /// The replay frame of render frame `t`, scanning on as far as needed (the frame that may be `t`'s is run
    /// rendered); None past the replay's end.
    fn replay_frame(&mut self, t: u64) -> anyhow::Result<Option<u32>> {
        if !self.skips.any() {
            let f = u64::from(self.start) + t;
            return Ok((f < u64::from(self.player.frames())).then_some(f as u32));
        }
        while self.kept.len() as u64 <= t {
            if self.scanned >= self.player.frames() {
                return Ok(None);
            }
            self.go_to(self.scanned)?;
            self.step(self.kept.len() as u64 == t)?;
            if !self.skips.leaves_out(self.player.nes().ram()) {
                self.kept.push(self.scanned);
            }
            self.scanned += 1;
        }
        Ok(Some(self.kept[t as usize]))
    }

    /// The first render frame from `t` on that draws something (any as played; a room in an overlay); None when
    /// nothing is drawn to the replay's end. Each candidate is played (the scan renders at most one frame).
    fn first_drawn(&mut self, t: u64) -> anyhow::Result<Option<u64>> {
        if let Some((at, first)) = self.first
            && at == t
        {
            return Ok(first);
        }
        let first = self.scan_first_drawn(t)?;
        self.first = Some((t, first));
        Ok(first)
    }

    fn scan_first_drawn(&mut self, mut t: u64) -> anyhow::Result<Option<u64>> {
        loop {
            let Some(f) = self.replay_frame(t)? else { return Ok(None) };
            if self.mode == ReplayMode::AsPlayed {
                return Ok(Some(t));
            }
            // The scan may just have run `f`; else stand before it and run it.
            if self.player.frame() != f + 1 {
                self.go_to(f)?;
                self.step(false)?;
            }
            if play_area_origin(self.player.nes().ram(), &self.track).is_some() {
                return Ok(Some(t));
            }
            t += 1;
        }
    }

    fn frame(&mut self, t: u64) -> anyhow::Result<Drawn> {
        if let Some((at, drawn)) = &self.last
            && *at == t
        {
            return Ok(drawn.clone());
        }
        let Some(f) = self.replay_frame(t)? else {
            self.last = Some((t, (None, None)));
            return Ok((None, None));
        };
        let ready = self.player.frame() == f + 1 && self.rendered.is_some_and(|(r, _)| r == f);
        if !ready {
            self.go_to(f)?;
            self.step(true)?;
        }
        let (_, track) = self.rendered.context("the frame was not rendered")?;
        let nes = self.player.nes();
        let pixels = nes.pixels().context("the frame was not rendered")?;
        let (frame, link) = match self.mode {
            ReplayMode::AsPlayed => (
                Some(LiveFrame { image: Arc::new(to_rgba(pixels, 0, SCREEN_H)), x: 0, y: 0 }),
                Some(link_on_screen(&track)),
            ),
            ReplayMode::Overlay => match play_area_origin(nes.ram(), &track) {
                Some((x, y)) => (
                    Some(LiveFrame { image: Arc::new(to_rgba(pixels, PLAY_TOP, SCREEN_H)), x, y }),
                    link_centre(nes.ram(), &track),
                ),
                None => (None, None),
            },
        };
        self.last = Some((t, (frame.clone(), link)));
        Ok((frame, link))
    }
}

/// Screen rows `top..bottom` as RGBA.
fn to_rgba(pixels: &[u8; SCREEN_W * SCREEN_H], top: usize, bottom: usize) -> Image {
    let mut image = Image::new(SCREEN_W as u32, (bottom - top) as u32);
    for (out, &index) in image.rgba.chunks_exact_mut(4).zip(&pixels[top * SCREEN_W..bottom * SCREEN_W]) {
        let [r, g, b] = PALETTE[usize::from(index & 0x3F)];
        out.copy_from_slice(&[r, g, b, 255]);
    }
    image
}

/// A replay as a live render.
pub struct ReplayRender {
    stream: Mutex<Stream>,
    mode: ReplayMode,
    skips: Skips,
    frames: u32,
    start: u32,
    rom: Arc<Rom>,
    bytes: Arc<Vec<u8>>,
    /// What identifies it: the replay file's SHA-1, the mode with its skips, and the start.
    pub key: String,
}

impl ReplayRender {
    /// The replay file's SHA-1.
    pub fn sha1(&self) -> &str {
        self.key.split('/').next().expect("the key starts with the SHA-1")
    }
}

impl std::fmt::Debug for ReplayRender {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReplayRender").field("key", &self.key).field("mode", &self.mode).field("skips", &self.skips).finish_non_exhaustive()
    }
}

impl ReplayRender {
    /// A replay's bytes played on `rom` (power on or an embedded state; a replay from a named state file is
    /// refused), drawn in `mode` from replay frame `start`, leaving out the frames of `skips` (an overlay leaves the
    /// menuing out whatever `skips` says).
    pub fn open(rom: Arc<Rom>, bytes: Vec<u8>, mode: ReplayMode, skips: Skips, start: u32) -> anyhow::Result<ReplayRender> {
        ReplayRender::with_marks(rom, Arc::new(bytes), mode, skips, start, BTreeMap::new())
    }

    /// The same replay drawn another way: `mode`, `skips` and `start` as [`ReplayRender::open`] takes them. The
    /// marks this render's player has kept come along, so the new one seeks as fast at once.
    pub fn reopen(&self, mode: ReplayMode, skips: Skips, start: u32) -> anyhow::Result<ReplayRender> {
        let marks = self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner).marks.clone();
        ReplayRender::with_marks(Arc::clone(&self.rom), Arc::clone(&self.bytes), mode, skips, start, marks)
    }

    fn with_marks(
        rom: Arc<Rom>,
        bytes: Arc<Vec<u8>>,
        mode: ReplayMode,
        skips: Skips,
        start: u32,
        marks: BTreeMap<u32, (PlayerMark, Track)>,
    ) -> anyhow::Result<ReplayRender> {
        let skips = Skips { menus: skips.menus || mode == ReplayMode::Overlay, ..skips };
        let sha1 = sha1_smol::Sha1::from(&bytes[..]).digest().to_string();
        let replay = Replay::parse(bytes.to_vec()).context("read the replay")?;
        let frames = replay.frames();
        if start >= frames {
            bail!("start frame {start} is past the replay's {frames} frames");
        }
        let player = Player::open(Arc::clone(&rom), replay, &|name| {
            Err(std::io::Error::other(format!("the replay starts from state file {name}, which videos do not read")))
        })
        .context("play the replay")?;
        let mut mode_name = String::from(match mode {
            ReplayMode::AsPlayed => "as-played",
            ReplayMode::Overlay => "overlay",
        });
        if skips.menus && mode == ReplayMode::AsPlayed {
            mode_name.push_str("-skip-menus");
        }
        if skips.scrolls {
            mode_name.push_str("-skip-scrolls");
        }
        let stream = Stream {
            player,
            mode,
            skips,
            start,
            kept: Vec::new(),
            scanned: start,
            track: Track::default(),
            rendered: None,
            marks,
            last: None,
            first: None,
        };
        Ok(ReplayRender {
            stream: Mutex::new(stream),
            mode,
            skips,
            frames,
            start,
            rom,
            bytes,
            key: format!("{sha1}/{mode_name}/{start}"),
        })
    }

    /// The replay's index (`crate::visits`), kept in `assets` (made on first use: one pass over the replay).
    pub fn replay_index(&self, assets: &Assets, progress: impl FnMut(u32, u32)) -> anyhow::Result<ReplayIndex> {
        assets.replay_index(Arc::clone(&self.rom), self.bytes.to_vec(), progress)
    }

    /// This render's timeline over the replay (its start, the frames it leaves out), from the replay's index.
    pub fn timeline(&self, index: &ReplayIndex) -> Timeline {
        let leave_out = (u8::from(self.skips.menus) * MENUING) | (u8::from(self.skips.scrolls) * SCROLLING);
        Timeline::new(&index.flags, self.start, leave_out)
    }

    /// A camera's path that keeps Link in the middle of its view, one place a frame of this render (an overlay's:
    /// in the world; `crate::visits::follow_path`).
    pub fn follow_path(&self, index: &ReplayIndex) -> Vec<Option<(f32, f32)>> {
        crate::visits::follow_path(index, &self.timeline(index))
    }

    pub fn mode(&self) -> ReplayMode {
        self.mode
    }

    /// The frames left out (an overlay's menus always).
    pub fn skips(&self) -> Skips {
        self.skips
    }

    /// The replay's input frames, and the render's frames at most (fewer when frames are left out).
    pub fn replay_frames(&self) -> u32 {
        self.frames
    }

    pub fn start(&self) -> u32 {
        self.start
    }

    /// The replay frame render frame `t` shows (None past the end).
    pub fn replay_frame(&self, t: u64) -> anyhow::Result<Option<u32>> {
        self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner).replay_frame(t)
    }

    /// The first render frame from `t` on that draws something: `t` as played, the first frame showing a room in an
    /// overlay (a power-on replay shows none through its title and file select); None when nothing is drawn to the end.
    pub fn first_drawn(&self, t: u64) -> anyhow::Result<Option<u64>> {
        self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner).first_drawn(t)
    }

    /// Where the centre of Link's sprite is at render frame `t`, in the render's area (the world in an overlay, the
    /// screen as played), as the frame draws him; None when the frame draws nothing.
    pub fn link_at(&self, t: u64) -> anyhow::Result<Option<(i32, i32)>> {
        Ok(self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner).frame(t)?.1)
    }
}

impl Live for ReplayRender {
    fn size(&self) -> (u32, u32) {
        match self.mode {
            ReplayMode::AsPlayed => (SCREEN_W as u32, SCREEN_H as u32),
            ReplayMode::Overlay => (world::WIDTH, world::HEIGHT),
        }
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        Ok(self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner).frame(t)?.0)
    }
}

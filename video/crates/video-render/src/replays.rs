//! Replays as renders (`video/DESIGN.md` "Replays"): a `TFREPLAY` played on the emulator, frame by frame, as a live
//! render ([`crate::canvas::Live`]) in one of two modes.
//!
//! - **As played** ([`ReplayMode::AsPlayed`]): the whole 256 x 240 screen as the game draws it, status bar and all,
//!   what `play-zelda.py` shows.
//! - **Overlay** ([`ReplayMode::Overlay`]): only the play area (256 x 176, no status bar), drawn in the world
//!   ([`crate::world`]) where `zelda::screen`'s [`Tracker`] says the frame's picture is ([`picture_origin`]): over
//!   the overworld or the dungeons the room is replaced by the game being played, and during a room scroll the play
//!   area slides from one room to the next as the screen does. Never menuing: menu frames are always left out. A
//!   picture of no place after one with a place (a level load: game modes 2 and 3, the screen black, into and out of
//!   every dungeon) is drawn where the last picture with a place was, so the room the camera is on goes black as the
//!   game's screen does, never showing what is under it (the owner, Nov 30: "a frame or more of the 'last screen'
//!   shown of that room"); before the first (the title, the file select) nothing is drawn.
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
use crate::highlight::{Mark, Painter, Targeting};
use crate::canvas::{Live, LiveFrame};
use crate::visits::{MENUING, ReplayIndex, SCROLLING, Timeline};
use crate::world::{self, room_origin};
use crate::Image;
use anyhow::{Context, bail};
use replay::{Player, PlayerMark, Replay};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};
use zcore::Rom;
use zcore::tracks::Mix;
use zcore::machine::PALETTE;
use zelda::screen::{Frame, Picture, Screen, Tracker, menuing};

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
        (self.menus && menuing(ram)) || (self.scrolls && matches!(Screen::read(ram), Screen::Scroll(_)))
    }
}

/// NES screen size.
const SCREEN_W: usize = 256;
const SCREEN_H: usize = 240;
/// The play area's first screen row (below the status bar).
const PLAY_TOP: usize = 64;

/// Where the play area's top-left is in the world for a frame whose picture is `picture`: its place's room plus the
/// scroll's slide; None when it shows no place.
pub fn picture_origin(picture: &Picture) -> Option<(i32, i32)> {
    let place = picture.place?;
    let (x, y) = room_origin(place.level, place.room);
    Some((x + picture.offset.0, y + picture.offset.1))
}

/// The centre of Link's sprite on the screen as `picture` draws it: its top row on screen Y + 1, 16 x 16.
pub fn link_on_screen(picture: &Picture) -> (i32, i32) {
    (i32::from(picture.link.0) + 8, i32::from(picture.link.1) + 1 + 8)
}

/// The centre of Link's sprite in the world for a frame whose picture is `picture`: where the overlay puts the
/// picture plus where his sprite is drawn on it; None when the overlay draws nothing.
pub fn link_centre(picture: &Picture) -> Option<(i32, i32)> {
    let (x, y) = picture_origin(picture)?;
    let (lx, ly) = link_on_screen(picture);
    Some((x + lx, y + ly - PLAY_TOP as i32))
}

/// A frame as drawn: the picture (None: nothing drawn), Link's centre in the render's area, and what the run was
/// after, found in the picture (empty unless the render finds highlights).
type Drawn = (Option<LiveFrame>, Option<(i32, i32)>, Arc<Vec<Mark>>);
/// Where a frame's picture is: (x, y, width, height); None when nothing is drawn.
type Place = Option<(i32, i32, u32, u32)>;
/// Render frames whose place is remembered ([`Live::place`] asks for frames around the one drawn).
const PLACES_KEPT: usize = 8;
/// What a mark keeps: the player there, the tracker, and where the last picture with a place was.
type Kept = (PlayerMark, Tracker, Option<(i32, i32)>);

/// What a render finds its highlights with: the replay's targets over time and the pattern tables.
struct Finding {
    targeting: Targeting,
    painter: Painter,
    rom: Arc<Rom>,
}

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
    /// The tracker as the player stands now.
    track: Tracker,
    /// The replay frame the machine ran last, what the tracker read of it, and whether it was rendered.
    ran: Option<(u32, Frame, bool)>,
    /// Marks by replay frame, each with the tracker there.
    marks: BTreeMap<u32, Kept>,
    /// Where the last picture with a place was, as the player stands now (a picture of no place is drawn there).
    origin: Option<(i32, i32)>,
    /// The last frame drawn: render frame, picture and Link's centre.
    last: Option<(u64, Drawn)>,
    /// The places of the last frames drawn, by render frame.
    places: VecDeque<(u64, Place)>,
    /// The last `first_drawn` answer: from which render frame, and what.
    first: Option<(u64, Option<u64>)>,
    /// Highlights found as frames are drawn: what with, and the RAM the frame just run started from.
    finding: Option<Arc<Finding>>,
    before: Box<[u8; 0x800]>,
    /// An explicit timeline and the render frame it enters at ([`ReplayRender::planned`]).
    plan: Option<(Arc<Timeline>, u64)>,
}

impl Stream {
    /// Runs one input frame (rendered or not), keeping a mark where one is due and the tracker.
    fn step(&mut self, render: bool) -> anyhow::Result<bool> {
        let frame = self.player.frame();
        if frame.is_multiple_of(MARK_EVERY) && !self.marks.contains_key(&frame) {
            self.marks.insert(frame, (self.player.mark(), self.track, self.origin));
        }
        if self.finding.is_some() {
            self.before.copy_from_slice(self.player.nes().ram());
        }
        if !self.player.step(render)? {
            return Ok(false);
        }
        let read = self.track.after(self.player.nes().ram());
        self.origin = picture_origin(&read.drawn).or(self.origin);
        self.ran = Some((frame, read, render));
        Ok(true)
    }

    /// Stands the player where `frame` input frames have run.
    fn go_to(&mut self, frame: u32) -> anyhow::Result<()> {
        let here = self.player.frame();
        if frame < here || frame - here > MARK_EVERY {
            let back = self.marks.range(..=frame).next_back().map(|(f, m)| (*f, m.clone()));
            match back {
                Some((at, (mark, track, origin))) if at > here || frame < here => {
                    self.player.restore_mark(&mark);
                    self.track = track;
                    self.origin = origin;
                    self.ran = None;
                }
                None if frame < here => {
                    self.player.seek(0)?;
                    self.track = Tracker::default();
                    self.origin = None;
                    self.ran = None;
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
    /// rendered); None past the replay's end (or its plan's, or before its plan's entry).
    fn replay_frame(&mut self, t: u64) -> anyhow::Result<Option<u32>> {
        if let Some((timeline, delay)) = &self.plan {
            return Ok(t.checked_sub(*delay).and_then(|t| timeline.replay_frame(t)));
        }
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

    /// The first render frame from `t` on that draws something (any as played; a place in an overlay); None when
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
            if self.player.frame() != f + 1 || self.ran.is_none() {
                self.go_to(f)?;
                self.step(false)?;
            }
            let (_, frame, _) = self.ran.context("the frame was not run")?;
            if picture_origin(&frame.drawn).or(self.origin).is_some() {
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
        let drawn = self.draw(t)?;
        let place = drawn.0.as_ref().map(|f| (f.x, f.y, f.image.width, f.image.height));
        if self.places.len() == PLACES_KEPT {
            self.places.pop_front();
        }
        self.places.push_back((t, place));
        self.last = Some((t, drawn.clone()));
        Ok(drawn)
    }

    fn draw(&mut self, t: u64) -> anyhow::Result<Drawn> {
        let Some(f) = self.replay_frame(t)? else {
            return Ok((None, None, Arc::default()));
        };
        let ready = self.player.frame() == f + 1 && self.ran.is_some_and(|(r, _, rendered)| r == f && rendered);
        if !ready {
            self.go_to(f)?;
            self.step(true)?;
        }
        let (_, frame, _) = self.ran.context("the frame was not run")?;
        let pixels = self.player.nes().pixels().context("the frame was not rendered")?;
        let marks = match &self.finding {
            Some(finding) if crate::highlight::lights(&frame.drawn.screen) => {
                let targets = finding.targeting.at(f);
                Arc::new(finding.painter.find(finding.rom.prg(), &self.before, pixels, targets))
            }
            _ => Arc::default(),
        };
        Ok(match self.mode {
            ReplayMode::AsPlayed => (
                Some(LiveFrame { image: Arc::new(to_rgba(pixels, 0, SCREEN_H)), x: 0, y: 0 }),
                Some(link_on_screen(&frame.drawn)),
                marks,
            ),
            ReplayMode::Overlay => match picture_origin(&frame.drawn).or(self.origin) {
                Some((x, y)) => (
                    Some(LiveFrame { image: Arc::new(to_rgba(pixels, PLAY_TOP, SCREEN_H)), x, y }),
                    link_centre(&frame.drawn),
                    marks,
                ),
                None => (None, None, marks),
            },
        })
    }

    /// Where render frame `t`'s picture is: remembered when it was drawn lately, else drawn.
    fn place(&mut self, t: u64) -> anyhow::Result<Place> {
        if let Some(&(_, place)) = self.places.iter().find(|(at, _)| *at == t) {
            return Ok(place);
        }
        let (frame, _, _) = self.frame(t)?;
        Ok(frame.map(|f| (f.x, f.y, f.image.width, f.image.height)))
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
    /// The replay frame its passes over the replay stop at (`crate::horizon`): its index, its moments, its HUD.
    horizon: Option<u32>,
    /// What identifies it: the replay file's SHA-1, the mode with its skips, and the start (and its horizon).
    pub key: String,
}

impl ReplayRender {
    /// The replay file's SHA-1.
    pub fn sha1(&self) -> &str {
        self.key.split('/').next().expect("the key starts with the SHA-1")
    }

    fn stream(&self) -> std::sync::MutexGuard<'_, Stream> {
        self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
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
    /// marks this render's player has kept come along, so the new one seeks as fast at once, and so does its finding
    /// of highlights.
    pub fn reopen(&self, mode: ReplayMode, skips: Skips, start: u32) -> anyhow::Result<ReplayRender> {
        let marks = self.stream().marks.clone();
        let (rom, bytes) = (Arc::clone(&self.rom), Arc::clone(&self.bytes));
        let render = ReplayRender::with_marks(rom, bytes, mode, skips, start, marks)?.to_horizon(self.horizon);
        render.stream().finding.clone_from(&self.stream().finding);
        Ok(render)
    }

    /// This render with its passes over the replay (its index, moments, HUD) made only to replay frame `horizon`
    /// (`crate::horizon`; None: the whole replay): a scene shown to a place in the run needs nothing past it.
    pub fn to_horizon(mut self, horizon: Option<u32>) -> ReplayRender {
        if let Some(h) = horizon {
            self.key = format!("{}/to-{h}", self.key);
        }
        self.horizon = horizon;
        self
    }

    /// The replay frame its passes stop at (None: the whole replay).
    pub fn horizon(&self) -> Option<u32> {
        self.horizon
    }

    /// This render, finding as it draws each frame what the run was after (`crate::highlight`):
    /// [`ReplayRender::marks`], drawn by a [`crate::highlight::Highlights`] (over the screen as played, over the play
    /// area where an overlay puts it).
    pub fn highlighting(self) -> anyhow::Result<ReplayRender> {
        let replay = Replay::parse(self.bytes.to_vec()).context("read the replay")?;
        let (targeting, painter) = (Targeting::of(&replay)?, Painter::new(self.rom.prg()));
        let finding = Finding { targeting, painter, rom: Arc::clone(&self.rom) };
        self.stream().finding = Some(Arc::new(finding));
        Ok(self)
    }

    /// This render on an explicit timeline, entering at render frame `delay`: its frame `delay + i` shows replay
    /// frame `frames[i]` (never going back; a scene's fast-forward, its slow motion repeating frames, its cuts, its
    /// end), nothing before `delay` or past the last. Its skips and start no longer count; [`ReplayRender::frame_map`]
    /// is this timeline (from its entry).
    pub fn planned(mut self, frames: Vec<u32>, delay: u64) -> anyhow::Result<ReplayRender> {
        anyhow::ensure!(frames.windows(2).all(|w| w[0] <= w[1]), "a replay's timeline never goes back");
        if let Some(&last) = frames.last() {
            anyhow::ensure!(last < self.frames, "frame {last} is past the replay's {} frames", self.frames);
        }
        let digest = sha1_smol::Sha1::from(frames.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()).digest();
        self.key = format!("{}/plan-{digest}-from-{delay}", self.key);
        self.stream().plan = Some((Arc::new(Timeline::of_frames(frames)), delay));
        Ok(self)
    }

    /// Whether it finds what the run was after.
    pub fn highlights(&self) -> bool {
        self.stream().finding.is_some()
    }

    /// What render frame `t` was after, found in its picture (empty unless [`ReplayRender::highlighting`]).
    pub fn marks(&self, t: u64) -> anyhow::Result<Arc<Vec<Mark>>> {
        Ok(self.stream().frame(t)?.2)
    }

    fn with_marks(
        rom: Arc<Rom>,
        bytes: Arc<Vec<u8>>,
        mode: ReplayMode,
        skips: Skips,
        start: u32,
        marks: BTreeMap<u32, Kept>,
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
            track: Tracker::default(),
            ran: None,
            marks,
            origin: None,
            last: None,
            places: VecDeque::with_capacity(PLACES_KEPT),
            first: None,
            finding: None,
            before: Box::new([0; 0x800]),
            plan: None,
        };
        Ok(ReplayRender {
            stream: Mutex::new(stream),
            mode,
            skips,
            frames,
            start,
            rom,
            bytes,
            horizon: None,
            key: format!("{sha1}/{mode_name}/{start}"),
        })
    }

    /// The replay's index (`crate::visits`) to its horizon, kept in `assets` (made on first use: one pass over the
    /// replay to its horizon).
    pub fn replay_index(&self, assets: &Assets, progress: impl FnMut(u32, u32)) -> anyhow::Result<ReplayIndex> {
        assets.replay_index(Arc::clone(&self.rom), self.bytes.to_vec(), self.horizon, progress)
    }

    /// This render's timeline over the replay (its start, the frames it leaves out), from the replay's index.
    pub fn timeline(&self, index: &ReplayIndex) -> Timeline {
        let leave_out = (u8::from(self.skips.menus) * MENUING) | (u8::from(self.skips.scrolls) * SCROLLING);
        Timeline::new(&index.flags, self.start, leave_out)
    }

    /// The replay frame each of this render's frames shows: its plan's ([`ReplayRender::planned`], counted from its
    /// entry), else from the replay's index (made the first time, kept in `assets`) when it leaves frames out, else
    /// every frame from its start.
    pub fn frame_map(&self, assets: &Assets, progress: impl FnMut(u32, u32)) -> anyhow::Result<Timeline> {
        if let Some((timeline, _)) = &self.stream().plan {
            return Ok(Timeline::clone(timeline));
        }
        if !self.skips.any() {
            return Ok(Timeline::every(self.start, crate::horizon::frames(self.frames, self.horizon)));
        }
        Ok(self.timeline(&self.replay_index(assets, progress)?))
    }

    /// The game's sound on this render's frames (`frames`: its [`ReplayRender::frame_map`]), `mixes`' parts of it (one
    /// for the whole, or one a frame), kept under `dir` (`crate::sound::kept`).
    pub fn sound(&self, frames: &Timeline, mixes: &[Mix], dir: &std::path::Path) -> anyhow::Result<Vec<i16>> {
        crate::sound::kept(Arc::clone(&self.rom), self.bytes.to_vec(), frames, mixes, dir)
    }

    /// The replay file's bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// A camera's path that keeps Link in the middle of its view, one place a frame of this render (an overlay's:
    /// in the world; `crate::visits::follow_path`), on its plan's timeline when it has one (from its entry).
    pub fn follow_path(&self, index: &ReplayIndex) -> Vec<Option<(f32, f32)>> {
        crate::visits::follow_path(index, &self.own_timeline(index))
    }

    /// A camera's path that keeps the room its picture shows in the middle of its view, moving to the next room
    /// through a scroll's frames (`crate::visits::room_path`), on its plan's timeline when it has one.
    pub fn room_path(&self, index: &ReplayIndex) -> Vec<Option<(f32, f32)>> {
        crate::visits::room_path(index, &self.own_timeline(index))
    }

    /// Its timeline over the replay: its plan's (from its entry), else from the index.
    fn own_timeline(&self, index: &ReplayIndex) -> Timeline {
        match &self.stream().plan {
            Some((timeline, _)) => Timeline::clone(timeline),
            None => self.timeline(index),
        }
    }

    /// The render frame its plan enters at ([`ReplayRender::planned`]; 0 without one).
    pub fn entry(&self) -> u64 {
        self.stream().plan.as_ref().map_or(0, |(_, delay)| *delay)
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
        self.stream().replay_frame(t)
    }

    /// The first render frame from `t` on that draws something: `t` as played, the first frame showing a place in an
    /// overlay (a power-on replay shows none through its title and file select); None when nothing is drawn to the
    /// end.
    pub fn first_drawn(&self, t: u64) -> anyhow::Result<Option<u64>> {
        self.stream().first_drawn(t)
    }

    /// Where the centre of Link's sprite is at render frame `t`, in the render's area (the world in an overlay, the
    /// screen as played), as the frame draws him; None when the frame draws nothing.
    pub fn link_at(&self, t: u64) -> anyhow::Result<Option<(i32, i32)>> {
        Ok(self.stream().frame(t)?.1)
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
        Ok(self.stream().frame(t)?.0)
    }

    /// From the frames drawn lately (a stage asks where the frame before was and where this one is, then draws it):
    /// a place asked for again does not seek the emulator back.
    fn place(&self, t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
        self.stream().place(t)
    }
}

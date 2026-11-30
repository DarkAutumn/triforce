//! A speedrun's splits beside the run (`video/DESIGN.md` "Scenes"): each split (a level's Triforce piece touched, or
//! Zelda) with its boss, the run's time at it, its segment's difference to the world record's same segment (the
//! owner: "the +/- WR be for the segment, not the run to that point") and the record's time there, the timer running
//! from the frame Link is first controllable. Drawn frame by frame from the run's moments (`crate::moments`), `detail`
//! times finer than its canvas, laid out by its width (a unit, `u`, is a 400th of it). A segment faster than the
//! record's is gold, slower red: never red against green.

use crate::Image;
use crate::canvas::{Animation, Live, LiveFrame, animation_frame};
use crate::moments::Moments;
use crate::text::Font;
use crate::visits::Timeline;
use std::sync::Arc;

/// The NES's frames a second.
pub const FPS: f64 = 60.0988;

/// One split to compare with: its name, its level (`None`: Zelda), the world record's time at it (seconds), and its
/// icon (a boss's animation).
#[derive(Clone, Debug)]
pub struct Split {
    pub name: String,
    pub level: Option<u8>,
    pub wr: f64,
    pub icon: Option<Animation>,
}

/// What a panel says and draws with.
#[derive(Clone, Debug)]
pub struct Style {
    pub regular: Arc<Font>,
    pub bold: Arc<Font>,
    pub title: String,
    pub subtitle: String,
}

/// A boss icon: its animation and the box of opaque pixels over all its frames (x0, y0, x1, y1, inclusive), so every
/// frame is scaled and placed alike.
#[derive(Debug)]
struct Icon {
    animation: Animation,
    bounds: (u32, u32, u32, u32),
}

/// What a frame of the panel shows that changes: the time shown (tenths), the current split, the splits taken,
/// each icon's animation frame. Two frames alike are one picture.
type Shown = (u64, Option<usize>, usize, Vec<usize>);

/// The splits panel, a live render: frame `t` is the replay frame its timeline says (the run's time keeps counting
/// over frames the render leaves out: it is the run's).
#[derive(Debug)]
pub struct Panel {
    splits: Vec<Split>,
    icons: Vec<Option<Icon>>,
    /// The run's replay frame at each split, when it took it.
    ours: Vec<Option<u32>>,
    /// The replay frame the timer starts on.
    timer: u32,
    frames: Arc<Timeline>,
    width: u32,
    height: u32,
    detail: u32,
    style: Style,
    /// What never changes: the plate, its edge, the title, the column heads, the footer's line.
    plate: Image,
    /// The last frame drawn and what it shows.
    last: std::sync::Mutex<Option<(Shown, Arc<Image>)>>,
}

type Rgba = [u8; 4];

const TOP: [f32; 3] = [24.0, 32.0, 54.0];
const BOTTOM: [f32; 3] = [11.0, 15.0, 28.0];
const EDGE: Rgba = [52, 64, 104, 255];
const TITLE: Rgba = [232, 196, 104, 255];
const MUTED: Rgba = [138, 148, 176, 255];
const TEXT: Rgba = [236, 238, 246, 255];
/// A segment faster than the record's (the title's gold), one slower.
const FASTER: Rgba = [232, 196, 104, 255];
const BEHIND: Rgba = [255, 104, 104, 255];
const CURRENT: Rgba = [70, 100, 190, 80];
const STRIPE: Rgba = [96, 170, 255, 255];

/// The layout, in units of a 400th of the panel's width: the column's right edges (the run's time, its difference to
/// the record's, the record's), the rows' top and the footer's height.
const COLUMNS: [f32; 3] = [205.0, 300.0, 386.0];
const ROWS_TOP: f32 = 80.0;
const FOOTER: f32 = 80.0;

impl Panel {
    /// The panel of `splits` for a run with `moments`, `width` x `height` canvas pixels drawn `detail` times finer;
    /// frame t is replay frame `frames.replay_frame(t)`.
    pub fn new(
        splits: Vec<Split>,
        moments: &Moments,
        frames: Arc<Timeline>,
        (width, height): (u32, u32),
        detail: u32,
        style: Style,
    ) -> Panel {
        let ours = splits.iter().map(|s| moments.split(s.level)).collect();
        let timer = moments.controllable.unwrap_or(0);
        let icons = splits
            .iter()
            .map(|s| {
                let animation = s.icon.clone()?;
                let bounds = opaque_bounds(animation.frames.iter().map(|f| &f.render.image))?;
                Some(Icon { animation, bounds })
            })
            .collect();
        let (width, height, detail) = (width.max(1), height.max(1), detail.max(1));
        let plate = plate(width * detail, height * detail, &style);
        Panel {
            splits,
            icons,
            ours,
            timer,
            frames,
            width,
            height,
            detail,
            style,
            plate,
            last: std::sync::Mutex::new(None),
        }
    }

    /// The run's time at replay frame `f`, in seconds: 0 before the timer starts, held at the last split once taken.
    fn time(&self, f: u32) -> f64 {
        let end = self.ours.last().copied().flatten().filter(|_| self.ours.iter().all(Option::is_some));
        let f = end.map_or(f, |e| f.min(e));
        f64::from(f.saturating_sub(self.timer)) / FPS
    }

    /// What frame `f` shows that changes.
    fn shown(&self, f: u32) -> Shown {
        let tenths = (self.time(f) * 10.0).floor() as u64;
        let current = self.ours.iter().position(|o| o.is_none_or(|of| of > f));
        let taken = self.ours.iter().filter(|o| o.is_some_and(|of| of <= f)).count();
        let icons = self.icons.iter().flatten().map(|i| frame_index(&i.animation, u64::from(f))).collect();
        (tenths, current, taken, icons)
    }

    /// The panel at replay frame `f`.
    pub fn draw(&self, f: u32) -> Image {
        let mut image = self.plate.clone();
        let w = image.width as f32;
        let u = w / 400.0;
        let hu = image.height as f32 / u;
        let regular = &self.style.regular;
        let cols = COLUMNS.map(|c| c * u);
        let row_h = ((hu - FOOTER - ROWS_TOP) / self.splits.len().max(1) as f32).min(42.0);
        let now = self.time(f);
        let current = self.ours.iter().position(|o| o.is_none_or(|of| of > f));
        // Where each segment began, ours and the record's: the split before it (the timer's start for the first).
        let began = |i: usize| -> (f64, f64) {
            match i.checked_sub(1) {
                Some(p) => (self.ours[p].map_or(0.0, |of| self.time(of)), self.splits[p].wr),
                None => (0.0, 0.0),
            }
        };
        for (i, split) in self.splits.iter().enumerate() {
            let top = (ROWS_TOP + row_h * i as f32) * u;
            let mid = top + row_h * u / 2.0;
            let base = mid + 4.5 * u;
            let done = self.ours[i].filter(|&of| of <= f).map(|of| self.time(of));
            if current == Some(i) && f >= self.timer {
                fill_rect(&mut image, (4.0 * u, top + 1.0 * u, w - 4.0 * u, top + row_h * u - 1.0 * u), CURRENT);
                fill_rect(&mut image, (4.0 * u, top + 1.0 * u, 7.0 * u, top + row_h * u - 1.0 * u), STRIPE);
            }
            if let Some(icon) = &self.icons[i] {
                let frame = &icon.animation.at(animation_frame(u64::from(f), 1.0)).image;
                draw_icon(&mut image, frame, icon.bounds, (20.0 * u, mid), (row_h - 8.0).min(30.0) * u);
            }
            let name_color = if done.is_some() || current == Some(i) { TEXT } else { MUTED };
            regular.draw(&mut image, &split.name, 13.0 * u, 48.0 * u, base, name_color);
            // The +/- column is the segment's: our time from the split before against the record's.
            let (ours_began, wr_began) = began(i);
            let wr_segment = split.wr - wr_began;
            match done {
                Some(at) => {
                    right_aligned(regular, &mut image, &clock(at), 13.0 * u, cols[0], base, TEXT);
                    let off = (at - ours_began) - wr_segment;
                    let color = if off <= 0.0 { FASTER } else { BEHIND };
                    right_aligned(regular, &mut image, &delta(off), 12.0 * u, cols[1], base, color);
                }
                None if current == Some(i) && f >= self.timer => {
                    right_aligned(regular, &mut image, &clock(now), 13.0 * u, cols[0], base, TEXT);
                    // Counting once the record had done this segment, from +0.0.
                    let over = (now - ours_began) - wr_segment;
                    if over >= 0.0 {
                        right_aligned(regular, &mut image, &delta(over), 12.0 * u, cols[1], base, BEHIND);
                    }
                }
                None => {}
            }
            right_aligned(regular, &mut image, &clock(split.wr), 13.0 * u, cols[2], base, MUTED);
        }
        let timer_color = match current {
            Some(i) if now > self.splits[i].wr => BEHIND,
            _ => TEXT,
        };
        right_aligned(&self.style.bold, &mut image, &clock(now), 44.0 * u, cols[2], (hu - 22.0) * u, timer_color);
        image
    }

    /// Frame `f`'s picture: the last one again when it shows the same (the time moves a tenth every 6 frames).
    fn picture(&self, f: u32) -> Arc<Image> {
        let shown = self.shown(f);
        let mut last = self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((s, image)) = last.as_ref()
            && *s == shown
        {
            return Arc::clone(image);
        }
        drop(last);
        let image = Arc::new(self.draw(f));
        last = self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *last = Some((shown, Arc::clone(&image)));
        image
    }
}

/// What every frame of a `w` x `h` panel shares: the plate (a rounded rectangle darker down, edged), the title and
/// subtitle, the column heads and the footer's line.
fn plate(w: u32, h: u32, style: &Style) -> Image {
    let mut image = Image::new(w, h);
    let (wf, hf) = (w as f32, h as f32);
    let u = wf / 400.0;
    let hu = hf / u;
    fill_rounded(&mut image, (0.0, 0.0, wf, hf), 10.0 * u, |y| {
        let k = y / hf;
        let c = |i: usize| (TOP[i] + (BOTTOM[i] - TOP[i]) * k) as u8;
        [c(0), c(1), c(2), 245]
    });
    stroke_rounded(&mut image, (0.0, 0.0, wf, hf), 10.0 * u, 1.0 * u, EDGE);
    style.bold.draw(&mut image, &style.title, 17.0 * u, 16.0 * u, 32.0 * u, TITLE);
    style.regular.draw(&mut image, &style.subtitle, 11.0 * u, 16.0 * u, 50.0 * u, MUTED);
    for (label, right) in ["Time", "+/- WR", "WR"].iter().zip(COLUMNS) {
        right_aligned(&style.regular, &mut image, label, 9.5 * u, right * u, 72.0 * u, MUTED);
    }
    let line = (hu - FOOTER + 4.0) * u;
    fill_rect(&mut image, (12.0 * u, line, wf - 12.0 * u, line + 1.0 * u), EDGE);
    image
}

/// The index of `animation`'s frame at `t`.
fn frame_index(animation: &Animation, t: u64) -> usize {
    let mut left = t % animation.period().max(1);
    for (i, frame) in animation.frames.iter().enumerate() {
        if left < u64::from(frame.duration) {
            return i;
        }
        left -= u64::from(frame.duration);
    }
    animation.frames.len().saturating_sub(1)
}

/// The box of opaque pixels over all `images` (x0, y0, x1, y1, inclusive); None when none has any.
fn opaque_bounds<'a>(images: impl Iterator<Item = &'a Image>) -> Option<(u32, u32, u32, u32)> {
    let mut bounds: Option<(u32, u32, u32, u32)> = None;
    for image in images {
        for y in 0..image.height {
            for x in 0..image.width {
                if image.pixel(x, y)[3] > 0 {
                    let (x0, y0, x1, y1) = bounds.unwrap_or((x, y, x, y));
                    bounds = Some((x0.min(x), y0.min(y), x1.max(x), y1.max(y)));
                }
            }
        }
    }
    bounds
}

impl Live for Panel {
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        // Past the replay's end the panel holds its last frame.
        let f = self.frames.replay_frame(t).or_else(|| self.frames.frames().last().copied()).unwrap_or(0);
        Ok(Some(LiveFrame { image: self.picture(f), x: 0, y: 0 }))
    }

    fn place(&self, _t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
        Ok(Some((0, 0, self.width * self.detail, self.height * self.detail)))
    }

    fn in_order(&self) -> bool {
        false
    }

    fn detail(&self) -> u32 {
        self.detail
    }
}

/// `m:ss.t` (`h:mm:ss.t` past an hour).
pub fn clock(seconds: f64) -> String {
    let tenths = (seconds.max(0.0) * 10.0).floor() as u64;
    let (s, t) = (tenths / 10, tenths % 10);
    let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
    if h > 0 { format!("{h}:{m:02}:{s:02}.{t}") } else { format!("{m}:{s:02}.{t}") }
}

/// A difference: `+s.t` under a minute, `+m:ss.t` past it (`-` ahead).
pub fn delta(seconds: f64) -> String {
    let sign = if seconds < 0.0 { "-" } else { "+" };
    let a = seconds.abs();
    if a < 60.0 { format!("{sign}{:.1}", (a * 10.0).floor() / 10.0) } else { format!("{sign}{}", clock(a)) }
}

fn right_aligned(font: &Font, image: &mut Image, text: &str, px: f32, right: f32, baseline: f32, color: Rgba) {
    let x = right - font.width(text, px);
    font.draw(image, text, px, x, baseline, color);
}

/// Fill a rectangle (x0, y0, x1, y1) blending `color` over.
pub fn fill_rect(image: &mut Image, (x0, y0, x1, y1): (f32, f32, f32, f32), color: Rgba) {
    let (w, h) = (image.width as i32, image.height as i32);
    for y in (y0.round() as i32).max(0)..(y1.round() as i32).min(h) {
        for x in (x0.round() as i32).max(0)..(x1.round() as i32).min(w) {
            let i = (y as usize * w as usize + x as usize) * 4;
            crate::canvas::over(&mut image.rgba[i..i + 4], color);
        }
    }
}

/// How much of the pixel at (x, y) is inside a rounded rectangle (its edge smoothed over a pixel).
fn rounded_cover(x: f32, y: f32, (x0, y0, x1, y1): (f32, f32, f32, f32), r: f32) -> f32 {
    let (px, py) = (x + 0.5, y + 0.5);
    let qx = (x0 + r - px).max(px - (x1 - r)).max(0.0);
    let qy = (y0 + r - py).max(py - (y1 - r)).max(0.0);
    let outside = (qx * qx + qy * qy).sqrt() - r;
    let inside_box = (px - x0).min(x1 - px).min(py - y0).min(y1 - py);
    let d = if qx > 0.0 && qy > 0.0 { -outside } else { inside_box.min(r - outside.max(-r)) };
    (d + 0.5).clamp(0.0, 1.0)
}

/// Fill a rounded rectangle, each row's colour from `color(y)` (straight alpha), its edge smooth.
pub fn fill_rounded(image: &mut Image, rect: (f32, f32, f32, f32), r: f32, color: impl Fn(f32) -> Rgba) {
    let (w, h) = (image.width, image.height);
    for y in 0..h {
        let c = color(y as f32);
        for x in 0..w {
            let cover = rounded_cover(x as f32, y as f32, rect, r);
            if cover > 0.0 {
                let i = ((y * w + x) * 4) as usize;
                let a = (f32::from(c[3]) * cover).round() as u8;
                crate::canvas::over(&mut image.rgba[i..i + 4], [c[0], c[1], c[2], a]);
            }
        }
    }
}

/// A rounded rectangle's edge, `thick` wide inside it.
pub fn stroke_rounded(image: &mut Image, (x0, y0, x1, y1): (f32, f32, f32, f32), r: f32, thick: f32, color: Rgba) {
    let (w, h) = (image.width, image.height);
    let inner = (x0 + thick, y0 + thick, x1 - thick, y1 - thick);
    for y in 0..h {
        for x in 0..w {
            let cover = rounded_cover(x as f32, y as f32, (x0, y0, x1, y1), r)
                - rounded_cover(x as f32, y as f32, inner, (r - thick).max(0.0));
            if cover > 0.0 {
                let i = ((y * w + x) * 4) as usize;
                let a = (f32::from(color[3]) * cover).round() as u8;
                crate::canvas::over(&mut image.rgba[i..i + 4], [color[0], color[1], color[2], a]);
            }
        }
    }
}

/// Draw `icon`'s part inside `bounds` (the opaque box over all its animation's frames, which share one size) as big
/// as fits a `size` square, centred on (`cx`, `cy`): every frame scaled and placed alike. Each output pixel is the
/// icon pixel under its centre (the panel is drawn finer than it is shown, which smooths it).
fn draw_icon(image: &mut Image, icon: &Image, (x0, y0, x1, y1): (u32, u32, u32, u32), (cx, cy): (f32, f32), size: f32) {
    if x1 >= icon.width || y1 >= icon.height {
        return;
    }
    let (w, h) = ((x1 - x0 + 1) as f32, (y1 - y0 + 1) as f32);
    let s = size / w.max(h);
    let (ow, oh) = ((w * s).round() as i32, (h * s).round() as i32);
    let (ox, oy) = ((cx - ow as f32 / 2.0).round() as i32, (cy - oh as f32 / 2.0).round() as i32);
    for y in 0..oh {
        for x in 0..ow {
            let sx = x0 + (((x as f32 + 0.5) / s) as u32).min(x1 - x0);
            let sy = y0 + (((y as f32 + 0.5) / s) as u32).min(y1 - y0);
            let p = icon.pixel(sx, sy);
            let (dx, dy) = (ox + x, oy + y);
            if p[3] == 0 || dx < 0 || dy < 0 || dx >= image.width as i32 || dy >= image.height as i32 {
                continue;
            }
            let i = ((dy as u32 * image.width + dx as u32) * 4) as usize;
            crate::canvas::over(&mut image.rgba[i..i + 4], p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_read_as_a_split_timer_shows_them() {
        assert_eq!(clock(124.9), "2:04.9");
        assert_eq!(clock(27.0 * 60.0 + 40.84), "27:40.8");
        assert_eq!(clock(3725.0), "1:02:05.0");
        assert_eq!(delta(7.66), "+7.6");
        assert_eq!(delta(-1.1), "-1.1");
        assert_eq!(delta(552.3), "+9:12.3");
    }

    fn game_style() -> Option<Style> {
        let rom = zcore::Rom::from_ines(&test_rom::bytes()?).ok()?;
        let font = Arc::new(Font::game(rom.prg()));
        Some(Style { regular: Arc::clone(&font), bold: font, title: "T".into(), subtitle: "S".into() })
    }

    fn split(name: &str, level: Option<u8>, wr: f64) -> Split {
        Split { name: name.into(), level, wr, icon: None }
    }

    /// The +/- column is each segment's against the record's same segment: one faster is gold (`-10.0`); the segment
    /// being run shows nothing until the record's time for it has passed, then counts from +0.0 in red; one taken
    /// slower is red. Never green.
    #[test]
    fn a_segment_is_measured_against_the_records_segment() {
        let Some(style) = game_style() else { return };
        let at = |seconds: f64| 100 + (seconds * FPS).round() as u32;
        let splits = vec![split("Level 3", Some(3), 130.0), split("Zelda", None, 400.0)];
        let moments = Moments { controllable: Some(100), triforces: vec![(3, at(120.0))], ..Moments::default() };
        let panel = Panel::new(splits, &moments, Arc::new(Timeline::every(0, 1)), (200, 200), 4, style.clone());
        // In the +/- WR column only (u is 2 image pixels here: its text ends at 600).
        let has = |image: &Image, c: Rgba| {
            (0..image.height).any(|y| {
                (420..600).any(|x| (0..3).all(|i| image.pixel(x, y)[i].abs_diff(c[i]) < 8))
            })
        };
        let early = panel.draw(at(121.5));
        assert!(has(&early, FASTER), "120 s against the record's 130: 10 s faster, gold");
        assert!(!has(&early, BEHIND), "Zelda's segment has just begun");
        assert!(!early.rgba.chunks_exact(4).any(|p| p[1] > 150 && p[0] < 100 && p[2] < 100), "no green");
        assert_eq!((early.width, early.height), (800, 800));
        // The record took 270 s from Level 3 to Zelda: ours shows nothing for 270 s of its own, then counts on.
        assert!(!has(&panel.draw(at(120.0 + 269.0)), BEHIND));
        assert!(has(&panel.draw(at(120.0 + 271.0)), BEHIND), "past the record's segment, short of its total (400)");
        let slow = Moments { controllable: Some(100), triforces: vec![(3, at(140.0))], ..Moments::default() };
        let one = vec![split("Level 3", Some(3), 130.0)];
        let taken = Panel::new(one, &slow, Arc::new(Timeline::every(0, 1)), (200, 200), 4, style).draw(at(141.0));
        assert!(has(&taken, BEHIND) && !has(&taken, FASTER), "140 s against 130: 10 s slower, red");
    }

    /// Once the last split is taken the timer holds; frames that show the same are one picture; before the timer
    /// starts nothing is lit.
    #[test]
    fn the_timer_stops_at_the_last_split() {
        let Some(style) = game_style() else { return };
        let moments = Moments { controllable: Some(100), zelda: Some(700), ..Moments::default() };
        let panel = Panel::new(vec![split("Zelda", None, 9.0)], &moments, Arc::new(Timeline::every(0, 1)), (200, 200),
                               2, style);
        assert_eq!(panel.time(700), panel.time(5000));
        assert_eq!(panel.draw(701).rgba, panel.draw(5000).rgba);
        let a = panel.picture(300);
        assert!(Arc::ptr_eq(&a, &panel.picture(302)), "the time shown moves every 6 frames: one picture");
        assert_eq!(panel.time(50), 0.0);
        let lit = |image: &Image| image.rgba.chunks_exact(4).any(|p| p[..3] == STRIPE[..3]);
        assert!(!lit(&panel.draw(50)) && lit(&panel.draw(300)));
    }

    /// An icon whose frames cover different extents is drawn in one box: frame by frame, the drawn part's box is
    /// the same.
    #[test]
    fn an_icon_keeps_its_box_as_it_animates() {
        let frame = |x: u32, y: u32| {
            let mut image = Image::new(16, 16);
            let i = ((y * 16 + x) * 4) as usize;
            image.rgba[i..i + 4].copy_from_slice(&[255, 0, 0, 255]);
            image
        };
        let (a, b) = (frame(2, 3), frame(12, 13));
        let bounds = opaque_bounds([&a, &b].into_iter()).unwrap();
        assert_eq!(bounds, (2, 3, 12, 13));
        let drawn_box = |icon: &Image| {
            let mut image = Image::new(64, 64);
            draw_icon(&mut image, icon, bounds, (32.0, 32.0), 44.0);
            opaque_bounds(std::iter::once(&image)).unwrap()
        };
        let (ba, bb) = (drawn_box(&a), drawn_box(&b));
        assert!(ba.0 < 20 && ba.1 < 20 && bb.2 > 44 && bb.3 > 44, "{ba:?} {bb:?}: the two pixels at the box's corners");
    }
}

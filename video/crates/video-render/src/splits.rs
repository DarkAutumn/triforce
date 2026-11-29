//! A speedrun's splits beside the run (`video/DESIGN.md` "Scenes"): each split (a level's Triforce piece touched, or
//! Zelda) with its boss, the run's time at it, the difference to the world record's and to the record holder's best
//! segment (his gold), the timer running from the frame Link is first controllable. Drawn frame by frame from the
//! run's moments (`crate::moments`), `detail` times finer than its canvas, laid out by its width (a unit, `u`, is a
//! 400th of it). Ahead is blue, behind red, a segment better than gold gold: never red against green.

use crate::Image;
use crate::canvas::{Animation, Live, LiveFrame, animation_frame};
use crate::moments::Moments;
use crate::text::Font;
use std::sync::Arc;

/// The NES's frames a second.
pub const FPS: f64 = 60.0988;

/// One split to compare with: its name, its level (`None`: Zelda), the world record's time at it and the record
/// holder's best time for its segment (seconds), and its icon (a boss's animation).
#[derive(Clone, Debug)]
pub struct Split {
    pub name: String,
    pub level: Option<u8>,
    pub wr: f64,
    pub gold: f64,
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

/// The splits panel, a live render: frame `t` is replay frame `start + t`.
#[derive(Debug)]
pub struct Panel {
    splits: Vec<Split>,
    /// The run's replay frame at each split, when it took it.
    ours: Vec<Option<u32>>,
    /// The replay frame the timer starts on.
    timer: u32,
    start: u32,
    width: u32,
    height: u32,
    detail: u32,
    style: Style,
}

type Rgba = [u8; 4];

const TOP: [f32; 3] = [24.0, 32.0, 54.0];
const BOTTOM: [f32; 3] = [11.0, 15.0, 28.0];
const EDGE: Rgba = [52, 64, 104, 255];
const TITLE: Rgba = [232, 196, 104, 255];
const MUTED: Rgba = [138, 148, 176, 255];
const DIM: Rgba = [96, 104, 130, 255];
const TEXT: Rgba = [236, 238, 246, 255];
const AHEAD: Rgba = [96, 170, 255, 255];
const BEHIND: Rgba = [255, 104, 104, 255];
const GOLD: Rgba = [255, 210, 74, 255];
const CURRENT: Rgba = [70, 100, 190, 80];
const STRIPE: Rgba = [96, 170, 255, 255];

impl Panel {
    /// The panel of `splits` for a run with `moments`, `width` x `height` canvas pixels drawn `detail` times finer;
    /// frame 0 is replay frame `start`.
    pub fn new(
        splits: Vec<Split>,
        moments: &Moments,
        start: u32,
        (width, height): (u32, u32),
        detail: u32,
        style: Style,
    ) -> Panel {
        let ours = splits.iter().map(|s| moments.split(s.level)).collect();
        let timer = moments.controllable.unwrap_or(0);
        Panel { splits, ours, timer, start, width: width.max(1), height: height.max(1), detail: detail.max(1), style }
    }

    /// The run's time at replay frame `f`, in seconds (0 before the timer starts).
    fn time(&self, f: u32) -> f64 {
        f64::from(f.saturating_sub(self.timer)) / FPS
    }

    /// The panel at replay frame `f`.
    pub fn draw(&self, f: u32) -> Image {
        let (w, h) = (self.width * self.detail, self.height * self.detail);
        let mut image = Image::new(w, h);
        let u = w as f32 / 400.0;
        let hu = h as f32 / u;
        // The plate: a rounded rectangle, darker down, edged.
        fill_rounded(&mut image, (0.0, 0.0, w as f32, h as f32), 10.0 * u, |y| {
            let k = y / h as f32;
            let c = |i: usize| (TOP[i] + (BOTTOM[i] - TOP[i]) * k) as u8;
            [c(0), c(1), c(2), 245]
        });
        stroke_rounded(&mut image, (0.0, 0.0, w as f32, h as f32), 10.0 * u, 1.0 * u, EDGE);
        let (regular, bold) = (&self.style.regular, &self.style.bold);
        bold.draw(&mut image, &self.style.title, 17.0 * u, 16.0 * u, 32.0 * u, TITLE);
        regular.draw(&mut image, &self.style.subtitle, 11.0 * u, 16.0 * u, 50.0 * u, MUTED);
        let cols = [250.0 * u, 318.0 * u, 386.0 * u];
        for (label, right) in ["Time", "+/-", "vs gold"].iter().zip(cols) {
            right_aligned(regular, &mut image, label, 9.5 * u, right, 72.0 * u, MUTED);
        }
        let footer = 96.0;
        let (rows_top, rows_bottom) = (80.0, hu - footer);
        let row_h = ((rows_bottom - rows_top) / self.splits.len().max(1) as f32).min(42.0);
        let now = self.time(f);
        let current = self.ours.iter().position(|o| o.is_none_or(|of| of > f));
        let mut wr_before = 0.0;
        let mut ours_before = Some(0.0);
        for (i, split) in self.splits.iter().enumerate() {
            let top = (rows_top + row_h * i as f32) * u;
            let mid = top + row_h * u / 2.0;
            let base = mid + 4.5 * u;
            let done = self.ours[i].filter(|&of| of <= f).map(|of| self.time(of));
            if current == Some(i) && f >= self.timer {
                fill_rect(&mut image, (4.0 * u, top + 1.0 * u, w as f32 - 4.0 * u, top + row_h * u - 1.0 * u), CURRENT);
                fill_rect(&mut image, (4.0 * u, top + 1.0 * u, 7.0 * u, top + row_h * u - 1.0 * u), STRIPE);
            }
            if let Some(icon) = &split.icon {
                let frame = &icon.at(animation_frame(u64::from(f), 1.0)).image;
                draw_icon(&mut image, frame, (20.0 * u, mid), (row_h - 8.0).min(30.0) * u);
            }
            let name_color = if done.is_some() || current == Some(i) { TEXT } else { MUTED };
            regular.draw(&mut image, &split.name, 13.0 * u, 48.0 * u, base, name_color);
            let wr_segment = split.wr - wr_before;
            match done {
                Some(at) => {
                    right_aligned(regular, &mut image, &clock(at), 13.0 * u, cols[0], base, TEXT);
                    let ahead = at - split.wr;
                    right_aligned(regular, &mut image, &delta(ahead), 12.0 * u, cols[1], base, pace(ahead));
                    if let Some(before) = ours_before {
                        let vs_gold = (at - before) - split.gold;
                        let color = if vs_gold <= 0.0 { GOLD } else { BEHIND };
                        right_aligned(regular, &mut image, &delta(vs_gold), 12.0 * u, cols[2], base, color);
                    }
                }
                None if current == Some(i) && f >= self.timer => {
                    right_aligned(regular, &mut image, &clock(now), 13.0 * u, cols[0], base, TEXT);
                    if now > split.wr {
                        right_aligned(regular, &mut image, &delta(now - split.wr), 12.0 * u, cols[1], base, BEHIND);
                    }
                }
                None => right_aligned(regular, &mut image, &clock(split.wr), 13.0 * u, cols[0], base, DIM),
            }
            let _ = wr_segment;
            ours_before = done;
            wr_before = split.wr;
        }
        let line = (hu - footer + 4.0) * u;
        fill_rect(&mut image, (12.0 * u, line, w as f32 - 12.0 * u, line + 1.0 * u), EDGE);
        let timer_color = match current {
            Some(i) if now > self.splits[i].wr => BEHIND,
            _ => TEXT,
        };
        right_aligned(bold, &mut image, &clock(now), 44.0 * u, cols[2], (hu - 38.0) * u, timer_color);
        let wr_total = self.splits.last().map_or(0.0, |s| s.wr);
        let sum_of_gold: f64 = self.splits.iter().map(|s| s.gold).sum();
        let footnote = format!("WR {}   ·   gold sum {}", clock(wr_total), clock(sum_of_gold));
        right_aligned(regular, &mut image, &footnote, 10.5 * u, cols[2], (hu - 14.0) * u, MUTED);
        image
    }
}

impl Live for Panel {
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        let f = u32::try_from(t + u64::from(self.start)).unwrap_or(u32::MAX);
        Ok(Some(LiveFrame { image: Arc::new(self.draw(f)), x: 0, y: 0 }))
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

/// Ahead (blue) or behind (red).
fn pace(seconds: f64) -> Rgba {
    if seconds <= 0.0 { AHEAD } else { BEHIND }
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

/// Draw `icon`'s drawn part (its box of opaque pixels) as big as fits a `size` square, centred on (`cx`, `cy`); each
/// output pixel the icon pixel under its centre (the panel is drawn finer than it is shown, which smooths it).
fn draw_icon(image: &mut Image, icon: &Image, (cx, cy): (f32, f32), size: f32) {
    let opaque = |x: u32, y: u32| icon.pixel(x, y)[3] > 0;
    let cols: Vec<u32> = (0..icon.width).filter(|&x| (0..icon.height).any(|y| opaque(x, y))).collect();
    let rows: Vec<u32> = (0..icon.height).filter(|&y| (0..icon.width).any(|x| opaque(x, y))).collect();
    let (Some(&x0), Some(&x1), Some(&y0), Some(&y1)) = (cols.first(), cols.last(), rows.first(), rows.last()) else {
        return;
    };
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

    /// The panel shows a split taken: its time, ahead in blue (never green), the gold difference in gold.
    #[test]
    fn a_split_taken_is_drawn_and_coloured() {
        let Ok(font) = Font::open(std::path::Path::new("/usr/share/fonts/noto/NotoSans-Regular.ttf")) else { return };
        let font = Arc::new(font);
        let style = Style { regular: Arc::clone(&font), bold: font, title: "T".into(), subtitle: "S".into() };
        let split = |name: &str, level, wr, gold| Split { name: name.into(), level, wr, gold, icon: None };
        let splits = vec![split("Level 3", Some(3), 130.0, 125.0), split("Zelda", None, 400.0, 250.0)];
        let moments = Moments { controllable: Some(100), triforces: vec![(3, 100 + 7212)], ..Moments::default() };
        let panel = Panel::new(splits, &moments, 0, (200, 200), 4, style);
        let image = panel.draw(100 + 7300);
        let has = |c: Rgba| image.rgba.chunks_exact(4).any(|p| (0..3).all(|i| p[i].abs_diff(c[i]) < 8));
        assert!(has(AHEAD), "120 s against the record's 130: ahead");
        assert!(has(GOLD), "a 120 s segment against a gold of 125: gold");
        assert!(!image.rgba.chunks_exact(4).any(|p| p[1] > 150 && p[0] < 100 && p[2] < 100), "no green");
        assert_eq!((image.width, image.height), (800, 800));
    }
}

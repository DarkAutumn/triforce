//! A network's weights as a flight (`video/DESIGN.md` "The network"): the plane `video/py/trivideo/network_weights.py`
//! lays every weight on (each tensor a block in its true shape, the network's parts in bands as the data flows), seen
//! first close enough to read its numbers, then zooming out over the whole of it, with a count of the numbers on the
//! screen. Close in each weight is a tile with its value written on it; zoomed out a pixel shows the strongest weight
//! it covers (a pyramid kept by the largest |w|, not the mean, so the picture keeps its colour).

use crate::Image;
use crate::canvas::{Live, LiveFrame};
use crate::network::grouped;
use crate::text::Font;
use anyhow::{Context, ensure};
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;

/// One tensor on the plane: its name, its box, its weights and the |w| its colours are scaled to.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub name: String,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub parameters: u64,
    pub scale: f32,
}

/// A part of the network: its name and its blocks' top left.
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub name: String,
    pub x: u32,
    pub y: u32,
}

/// The plane of a network's weights (`network_weights.py`): every weight's value (NaN where none is), its blocks and
/// parts, and where the flight begins.
#[derive(Debug)]
pub struct Plane {
    pub width: u32,
    pub height: u32,
    pub values: Vec<f32>,
    pub blocks: Vec<Block>,
    pub groups: Vec<Group>,
    pub parameters: u64,
    pub start: (f32, f32),
}

const MAGIC: &[u8] = b"TFWGT2\n";

impl Plane {
    pub fn open(path: &Path) -> anyhow::Result<Plane> {
        let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Plane::parse(&raw).with_context(|| format!("read {}", path.display()))
    }

    /// A plane from its file's bytes: the magic, a little-endian u32 header length, the JSON header, the values.
    pub fn parse(raw: &[u8]) -> anyhow::Result<Plane> {
        ensure!(raw.starts_with(MAGIC), "not a weights plane");
        let at = MAGIC.len();
        let length = u32::from_le_bytes(raw.get(at..at + 4).context("no header length")?.try_into()?) as usize;
        let header: Value = serde_json::from_slice(raw.get(at + 4..at + 4 + length).context("no header")?)?;
        let number = |v: &Value, k: &str| v[k].as_u64().with_context(|| format!("no {k}"));
        let (width, height) = (number(&header, "width")? as u32, number(&header, "height")? as u32);
        let data = &raw[at + 4 + length..];
        ensure!(data.len() == width as usize * height as usize * 4, "the values are not {width} x {height}");
        let values = data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let list = |k: &str| header[k].as_array().cloned().with_context(|| format!("no {k}"));
        let blocks = list("blocks")?
            .iter()
            .map(|b| {
                Ok(Block {
                    name: b["name"].as_str().unwrap_or("").to_owned(),
                    x: number(b, "x")? as u32,
                    y: number(b, "y")? as u32,
                    width: number(b, "width")? as u32,
                    height: number(b, "height")? as u32,
                    parameters: number(b, "parameters")?,
                    scale: b["scale"].as_f64().context("no scale")? as f32,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        for b in &blocks {
            ensure!(b.x + b.width <= width && b.y + b.height <= height, "{} runs off the plane", b.name);
        }
        let groups = list("groups")?
            .iter()
            .map(|g| {
                let name = g["name"].as_str().unwrap_or("").to_owned();
                Ok(Group { name, x: number(g, "x")? as u32, y: number(g, "y")? as u32 })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let start = header["start"].as_array().context("no start")?;
        let start = (start[0].as_f64().unwrap_or(0.0) as f32, start[1].as_f64().unwrap_or(0.0) as f32);
        Ok(Plane { width, height, values, blocks, groups, parameters: number(&header, "parameters")?, start })
    }

    /// How many weights lie in the plane's box `(x0, y0, x1, y1)`: each block's by the share of its box inside.
    pub fn visible(&self, view: (f32, f32, f32, f32)) -> u64 {
        let total: f64 = self
            .blocks
            .iter()
            .map(|b| {
                let (bx0, by0, bx1, by1) = (b.x as f32, b.y as f32, (b.x + b.width) as f32, (b.y + b.height) as f32);
                let w = (view.2.min(bx1) - view.0.max(bx0)).max(0.0);
                let h = (view.3.min(by1) - view.1.max(by0)).max(0.0);
                f64::from(w * h) / f64::from(b.width * b.height) * b.parameters as f64
            })
            .sum();
        (total.round() as u64).min(self.parameters)
    }
}

/// A level of the pyramid: each cell a weight's level (its value over its block's scale, -127 to 127) or [`EMPTY`];
/// level n's cell the strongest of the 2^n x 2^n weights under it.
#[derive(Debug)]
struct Level {
    width: u32,
    height: u32,
    cells: Vec<i16>,
}

const EMPTY: i16 = i16::MIN;

impl Level {
    fn at(&self, x: f32, y: f32) -> i16 {
        if x < 0.0 || y < 0.0 || x >= self.width as f32 || y >= self.height as f32 {
            return EMPTY;
        }
        self.cells[y as usize * self.width as usize + x as usize]
    }

    /// The level above: each cell the strongest of the four under it (by |level|, the sign kept).
    fn halved(&self) -> Level {
        let (width, height) = (self.width.div_ceil(2), self.height.div_ceil(2));
        let mut cells = vec![EMPTY; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                let mut best = EMPTY;
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (cx, cy) = (2 * x + dx, 2 * y + dy);
                    if cx < self.width && cy < self.height {
                        let c = self.cells[(cy * self.width + cx) as usize];
                        if c != EMPTY && (best == EMPTY || c.unsigned_abs() > best.unsigned_abs()) {
                            best = c;
                        }
                    }
                }
                cells[(y * width + x) as usize] = best;
            }
        }
        Level { width, height, cells }
    }
}

/// The pyramid of a plane: level 0 a cell a weight, up to a level no more than 16 cells across.
fn pyramid(plane: &Plane) -> Vec<Level> {
    let mut cells = vec![EMPTY; plane.values.len()];
    for b in &plane.blocks {
        for y in b.y..b.y + b.height {
            for x in b.x..b.x + b.width {
                let i = (y * plane.width + x) as usize;
                let v = plane.values[i];
                if v.is_finite() {
                    cells[i] = ((v / b.scale).clamp(-1.0, 1.0) * 127.0).round() as i16;
                }
            }
        }
    }
    let mut levels = vec![Level { width: plane.width, height: plane.height, cells }];
    while levels.last().is_some_and(|l| l.width.max(l.height) > 16) {
        let next = levels.last().map(Level::halved).expect("a level");
        levels.push(next);
    }
    levels
}

/// The background, and a weight's colour at its strongest, positive and negative.
const BACKGROUND: [u8; 3] = [8, 10, 18];
const POSITIVE: [u8; 3] = [60, 150, 255];
const NEGATIVE: [u8; 3] = [255, 150, 40];
/// Frames the flight holds on its first view, and on its last.
const HOLD: u64 = 120;
const REST: u64 = 180;
/// A weight's size in screen pixels at the start (on a screen 1080 high); the last view fits the plane into this
/// share of the screen above the counter's strip (`COUNTER` pixels on a screen 1080 high).
const CLOSE: f32 = 128.0;
const FIT: f32 = 0.94;
const COUNTER: f32 = 100.0;
/// From this size up a weight's tile has a dark edge; from `DIGITS_FROM` its value is written on it, fully from
/// `DIGITS_FULL`.
const GRID_FROM: f32 = 8.0;
const DIGITS_FROM: f32 = 56.0;
const DIGITS_FULL: f32 = 96.0;
const GOLD: [u8; 4] = [232, 196, 104, 255];
const MUTED: [u8; 3] = [150, 158, 186];

/// The flight over a plane: `width` x `height` pixels, `frames` long from scene frame `start` (its first view held
/// before, its last after).
#[derive(Debug)]
pub struct Flight {
    plane: Arc<Plane>,
    levels: Vec<Level>,
    width: u32,
    height: u32,
    start: u64,
    frames: u64,
    font: Arc<Font>,
}

/// How a weight of level `l` looks: from the background to its sign's colour by the square root of its strength.
fn colour(l: i16) -> [u8; 3] {
    if l == EMPTY {
        return BACKGROUND;
    }
    let s = (f32::from(l.unsigned_abs().min(127)) / 127.0).sqrt();
    mix(BACKGROUND, if l >= 0 { POSITIVE } else { NEGATIVE }, s)
}

fn mix(a: [u8; 3], b: [u8; 3], s: f32) -> [u8; 3] {
    std::array::from_fn(|k| (f32::from(a[k]) + (f32::from(b[k]) - f32::from(a[k])) * s).round() as u8)
}

impl Flight {
    pub fn new(plane: Arc<Plane>, width: u32, height: u32, start: u64, frames: u64, font: Arc<Font>) -> Flight {
        let levels = pyramid(&plane);
        Flight { plane, levels, width: width.max(1), height: height.max(1), start, frames, font }
    }

    /// The view at the flight's frame `t`: a weight's size in screen pixels and the plane point at the screen's
    /// centre. The size goes from [`CLOSE`] to the whole plane (above the counter) evenly in its logarithm (eased in
    /// and out); the centre from the start to the plane's middle so that the screen's width in weights changes
    /// evenly with it.
    pub fn view(&self, t: u64) -> (f32, (f32, f32)) {
        let zoom = self.frames.saturating_sub(HOLD + REST).max(1);
        let u = (t.saturating_sub(HOLD) as f32 / zoom as f32).clamp(0.0, 1.0);
        let e = u * u * (3.0 - 2.0 * u);
        let k = self.height as f32 / 1080.0;
        let c0 = CLOSE * k;
        let (pw, ph) = (self.plane.width as f32, self.plane.height as f32);
        let room = self.height as f32 - COUNTER * k;
        let c1 = (self.width as f32 / pw).min(room / ph) * FIT;
        let c = (c0.ln() + (c1.ln() - c0.ln()) * e).exp();
        let g = ((1.0 / c - 1.0 / c0) / (1.0 / c1 - 1.0 / c0)).clamp(0.0, 1.0);
        // The last centre: the plane's middle, a half counter strip lower on the plane so the plane sits above it.
        let (ex, ey) = (pw / 2.0, ph / 2.0 + COUNTER * k / 2.0 / c1);
        let (sx, sy) = self.plane.start;
        (c, (sx + (ex - sx) * g, sy + (ey - sy) * g))
    }

    /// The picture at the flight's frame `t`.
    pub fn picture(&self, t: u64) -> Image {
        let (w, h) = (self.width, self.height);
        let (c, (cx, cy)) = self.view(t);
        let (left, top) = (cx - w as f32 / 2.0 / c, cy - h as f32 / 2.0 / c);
        let mut image = Image::new(w, h);
        // The weights: level 0 close in (a dark edge round each tile from GRID_FROM), else the two pyramid levels
        // either side of the size, mixed.
        let (level, mix_up) = if c >= 1.0 {
            (0, 0.0)
        } else {
            let n = (1.0 / c).log2();
            let l = (n.floor() as usize).min(self.levels.len() - 1);
            (l, if l + 1 < self.levels.len() { n.fract() } else { 0.0 })
        };
        let scale = (1u32 << level) as f32;
        let edge = if c >= GRID_FROM { ((c - GRID_FROM) / 16.0).clamp(0.0, 1.0) } else { 0.0 };
        let edge_px = (c / 32.0).clamp(1.0, 3.0);
        for sy in 0..h {
            let ly = top + (sy as f32 + 0.5) / c;
            for sx in 0..w {
                let lx = left + (sx as f32 + 0.5) / c;
                let mut rgb = colour(self.levels[level].at(lx / scale, ly / scale));
                if mix_up > 0.0 {
                    let above = colour(self.levels[level + 1].at(lx / scale / 2.0, ly / scale / 2.0));
                    rgb = mix(rgb, above, mix_up);
                }
                if edge > 0.0 && ((lx.fract() * c) < edge_px || (ly.fract() * c) < edge_px) {
                    rgb = mix(rgb, BACKGROUND, edge);
                }
                let i = ((sy * w + sx) * 4) as usize;
                image.rgba[i..i + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
        let k = h as f32 / 1080.0;
        if c >= DIGITS_FROM {
            self.digits(&mut image, c, (left, top), ((c - DIGITS_FROM) / (DIGITS_FULL - DIGITS_FROM)).clamp(0.0, 1.0));
        }
        self.labels(&mut image, c, (left, top), k);
        // The count of the numbers on the screen, on a plate at the bottom.
        let shown = self.plane.visible((left, top, left + w as f32 / c, top + h as f32 / c));
        let text = format!("{} NUMBERS", grouped(shown));
        let px = 32.0 * k;
        let tw = self.font.width(&text, px);
        let (bx, by) = ((w as f32 - tw) / 2.0, h as f32 - 48.0 * k);
        fill(&mut image, (bx - 20.0 * k, by - 40.0 * k, bx + tw + 20.0 * k, by + 16.0 * k), BACKGROUND, 0.8);
        self.font.draw(&mut image, &text, px, bx, by, GOLD);
        image
    }

    /// Each weight's value written on its tile, `alpha` strong, at a weight size of `c` pixels.
    fn digits(&self, image: &mut Image, c: f32, (left, top): (f32, f32), alpha: f32) {
        // The game font's sizes are whole tiles of 8: the largest that fits six characters in the tile.
        let px = 8.0 * (c * 0.85 / 6.0 / 8.0).floor();
        if px < 8.0 || alpha <= 0.0 {
            return;
        }
        let colour = [240, 244, 255, (alpha * 230.0).round() as u8];
        let (x0, y0) = (left.floor().max(0.0) as u32, top.floor().max(0.0) as u32);
        let x1 = ((left + image.width as f32 / c).ceil() as u32).min(self.plane.width);
        let y1 = ((top + image.height as f32 / c).ceil() as u32).min(self.plane.height);
        let ascent = self.font.ascent(px);
        for y in y0..y1 {
            for x in x0..x1 {
                let v = self.plane.values[(y * self.plane.width + x) as usize];
                if !v.is_finite() {
                    continue;
                }
                let text = format!("{v:+.3}");
                let (mx, my) = ((x as f32 + 0.5 - left) * c, (y as f32 + 0.5 - top) * c);
                self.font.draw(image, &text, px, mx - self.font.width(&text, px) / 2.0, my + ascent / 2.0, colour);
            }
        }
    }

    /// The tensors' names over their blocks while they are wide enough on the screen (and the weights too small to
    /// read), and the parts' names once the plane is small.
    fn labels(&self, image: &mut Image, c: f32, (left, top): (f32, f32), k: f32) {
        let fade = |a: f32| (a.clamp(0.0, 1.0) * 255.0).round() as u8;
        let tensors = fade(((DIGITS_FROM - c) / 24.0).min((c - 0.45) / 0.3));
        if tensors > 0 {
            let px = 16.0 * k;
            for b in &self.plane.blocks {
                let name = b.name.replace(['_', '.'], " ").to_uppercase();
                let (x, y) = ((b.x as f32 - left) * c, (b.y as f32 - top) * c);
                if self.font.width(&name, px) <= b.width as f32 * c {
                    self.font.draw(image, &name, px, x, y - 8.0 * k, [MUTED[0], MUTED[1], MUTED[2], tensors]);
                }
            }
        }
        let parts = fade((1.4 - c) / 0.5);
        if parts > 0 {
            let px = 24.0 * k;
            for g in &self.plane.groups {
                let (x, y) = ((g.x as f32 - left) * c, (g.y as f32 - top) * c);
                self.font.draw(image, &g.name, px, x, y - 24.0 * k, [GOLD[0], GOLD[1], GOLD[2], parts]);
            }
        }
    }
}

/// `rgb` over the box `(x0, y0, x1, y1)` of `image` at `alpha`.
fn fill(image: &mut Image, (x0, y0, x1, y1): (f32, f32, f32, f32), rgb: [u8; 3], alpha: f32) {
    let clamp = |v: f32, most: u32| (v.max(0.0) as u32).min(most);
    for y in clamp(y0, image.height)..clamp(y1, image.height) {
        for x in clamp(x0, image.width)..clamp(x1, image.width) {
            let i = ((y * image.width + x) * 4) as usize;
            for (p, &c) in image.rgba[i..i + 3].iter_mut().zip(&rgb) {
                let under = f32::from(*p);
                *p = (under + (f32::from(c) - under) * alpha).round() as u8;
            }
        }
    }
}

impl Live for Flight {
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        let image = Arc::new(self.picture(t.saturating_sub(self.start)));
        Ok(Some(LiveFrame { image, x: 0, y: 0 }))
    }

    fn place(&self, _t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
        Ok(Some((0, 0, self.width, self.height)))
    }

    fn in_order(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plane of two 2 x 2 blocks side by side, its file as `network_weights.py` writes one.
    fn plane() -> Plane {
        let header = serde_json::json!({"width": 5, "height": 2, "parameters": 8, "start": [1, 1],
            "groups": [{"name": "A", "x": 0, "y": 0}],
            "blocks": [{"name": "a", "x": 0, "y": 0, "width": 2, "height": 2, "parameters": 4, "scale": 1.0},
                       {"name": "b", "x": 3, "y": 0, "width": 2, "height": 2, "parameters": 4, "scale": 0.5}]});
        let values = [0.5, -1.0, f32::NAN, 0.25, 0.0, 0.1, 0.2, f32::NAN, -0.5, 0.0];
        let text = header.to_string();
        let mut raw = MAGIC.to_vec();
        raw.extend((text.len() as u32).to_le_bytes());
        raw.extend(text.as_bytes());
        raw.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        Plane::parse(&raw).unwrap()
    }

    #[test]
    fn a_plane_reads_back_and_its_pyramid_keeps_the_strongest() {
        let plane = plane();
        assert_eq!((plane.width, plane.height, plane.blocks.len(), plane.start), (5, 2, 2, (1.0, 1.0)));
        let levels = pyramid(&plane);
        // Level 0: each weight over its block's scale; the gap between the blocks empty.
        assert_eq!(levels[0].cells, [64, -127, EMPTY, 64, 0, 13, 25, EMPTY, -127, 0]);
        // The level above: the strongest of each 2 x 2 (its sign kept).
        let above = levels[0].halved();
        assert_eq!((above.width, above.height), (3, 1));
        assert_eq!(above.cells, [-127, -127, 0]);
        assert_eq!(above.halved().cells, [-127, 0]);
    }

    #[test]
    fn the_count_is_what_the_screen_covers() {
        let plane = plane();
        assert_eq!(plane.visible((-10.0, -10.0, 10.0, 10.0)), 8, "all of it");
        assert_eq!(plane.visible((0.0, 0.0, 1.0, 1.0)), 1, "one weight");
        assert_eq!(plane.visible((2.0, 0.0, 3.0, 2.0)), 0, "the gap");
    }
}

//! Cameras (`video/DESIGN.md` "The model"): a rectangular view into a picture at any position and any zoom,
//! fractional included. Each output pixel is the area-weighted average of the picture pixels it covers, in linear
//! light with premultiplied alpha:
//!
//! - zoomed out, every covered pixel counts (no shimmer, no moiré, thin lines fade instead of blinking);
//! - zoomed in by a fraction, NES pixels stay sharp blocks of even size, only the one output pixel on a boundary
//!   mixing its two neighbours;
//! - at a whole-number zoom on whole-pixel positions, it is exactly nearest-neighbour.
//!
//! Zoomed out, it samples a [`Pyramid`] level (each a 2 x 2 average of the one below) on which the footprint of an
//! output pixel is 1 to 2 pixels wide, so a frame costs at most 3 x 3 reads a pixel whatever the zoom.

use crate::Image;
use anyhow::ensure;
use std::sync::{Arc, LazyLock, OnceLock};

/// The threads a picture is drawn on when nothing else is drawing beside it.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).min(16)
}

/// Output pixels [`Camera::inside`] keeps from a picture's edges: a zoomed-out level's edge pixel can average in the
/// transparent padding of an odd-sized level, and that pixel spans less than two output pixels.
const INSIDE_MARGIN: f64 = 2.0;

/// sRGB byte to linear light.
static TO_LINEAR: LazyLock<[f32; 256]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let c = i as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    })
});

/// Steps of the linear-to-sRGB table.
const ENCODE_STEPS: usize = 65536;

/// Linear light (quantized to 1/65535) to the nearest sRGB byte; exact on every value of [`TO_LINEAR`].
static TO_SRGB: LazyLock<Vec<u8>> = LazyLock::new(|| {
    let lin = &*TO_LINEAR;
    let mut out = vec![0u8; ENCODE_STEPS];
    let mut c = 0usize;
    for (i, slot) in out.iter_mut().enumerate() {
        let v = i as f32 / (ENCODE_STEPS - 1) as f32;
        while c < 255 && (lin[c + 1] - v).abs() <= (lin[c] - v).abs() {
            c += 1;
        }
        *slot = c as u8;
    }
    out
});

fn encode(linear: f32) -> u8 {
    TO_SRGB[(linear.clamp(0.0, 1.0) * (ENCODE_STEPS - 1) as f32).round() as usize]
}

/// A picture and its successive halvings: level `n` has one pixel per `2^n x 2^n` pixels of level 0. The halvings
/// are made the first time a camera zoomed out needs them (a live picture shot zoomed in never makes them).
pub struct Pyramid {
    base: Arc<Image>,
    above: OnceLock<Vec<Image>>,
}

impl Pyramid {
    pub fn new(image: Image) -> Pyramid {
        Pyramid::of(Arc::new(image))
    }

    /// A pyramid over a picture held elsewhere (no copy).
    pub fn of(base: Arc<Image>) -> Pyramid {
        Pyramid { base, above: OnceLock::new() }
    }

    pub fn width(&self) -> u32 {
        self.base.width
    }

    /// Whether every pixel of the picture is opaque.
    pub fn opaque(&self) -> bool {
        self.base.rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255)
    }

    pub fn height(&self) -> u32 {
        self.base.height
    }

    /// The number of levels: halvings down to a 1 x 1 picture.
    fn levels(&self) -> usize {
        let (mut w, mut h, mut n) = (self.base.width, self.base.height, 1);
        while w > 1 || h > 1 {
            (w, h, n) = (w.div_ceil(2), h.div_ceil(2), n + 1);
        }
        n
    }

    fn level(&self, n: usize) -> &Image {
        if n == 0 {
            return &self.base;
        }
        let above = self.above.get_or_init(|| {
            let mut above: Vec<Image> = Vec::new();
            for _ in 1..self.levels() {
                let next = halve(above.last().unwrap_or(&self.base));
                above.push(next);
            }
            above
        });
        &above[n - 1]
    }
}

/// One level up: each pixel the average of the 2 x 2 below it (a pixel past the edge counts as transparent).
fn halve(src: &Image) -> Image {
    let (w, h) = (src.width.div_ceil(2), src.height.div_ceil(2));
    let mut out = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut acc = Accumulator::default();
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (sx, sy) = (2 * x + dx, 2 * y + dy);
                if sx < src.width && sy < src.height {
                    acc.add(src.pixel(sx, sy), 0.25);
                } else {
                    acc.area += 0.25;
                }
            }
            let i = (y as usize * w as usize + x as usize) * 4;
            out.rgba[i..i + 4].copy_from_slice(&acc.finish());
        }
    }
    out
}

/// A weighted sum of straight-alpha sRGB pixels, in premultiplied linear light.
#[derive(Default)]
struct Accumulator {
    color: [f32; 3],
    alpha: f32,
    area: f32,
}

impl Accumulator {
    #[inline]
    fn add(&mut self, px: [u8; 4], weight: f32) {
        self.area += weight;
        if px[3] == 0 {
            return;
        }
        let a = weight * f32::from(px[3]) / 255.0;
        let lin = &*TO_LINEAR;
        for c in 0..3 {
            self.color[c] += a * lin[usize::from(px[c])];
        }
        self.alpha += a;
    }

    #[inline]
    fn finish(&self) -> [u8; 4] {
        if self.alpha <= 0.0 || self.area <= 0.0 {
            return [0; 4];
        }
        let a = (self.alpha / self.area * 255.0).round().clamp(0.0, 255.0) as u8;
        if a == 0 {
            return [0; 4];
        }
        let inv = 1.0 / self.alpha;
        [encode(self.color[0] * inv), encode(self.color[1] * inv), encode(self.color[2] * inv), a]
    }
}

/// A camera: the picture point at the output's top-left corner, the zoom (output pixels per picture pixel) and the
/// output size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub x: f64,
    pub y: f64,
    pub zoom: f64,
    pub width: u32,
    pub height: u32,
}

/// The source pixels one output column (or row) covers on a level, with the length of each inside the footprint.
fn taps(start: f64, footprint: f64, size: u32) -> Vec<(u32, f32)> {
    let end = start + footprint;
    let mut out = Vec::with_capacity(3);
    let mut i = start.floor();
    while i < end {
        let covered = (end.min(i + 1.0) - start.max(i)) as f32;
        if covered > 0.0 {
            // A tap past the picture still counts as area: transparent.
            out.push((if i >= 0.0 && i < f64::from(size) { i as u32 } else { u32::MAX }, covered));
        }
        i += 1.0;
    }
    out
}

/// Where a picture sits in the camera's world: its top-left corner and its (whole-number) scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub x: f64,
    pub y: f64,
    pub scale: f64,
}

impl Place {
    pub const ORIGIN: Place = Place { x: 0.0, y: 0.0, scale: 1.0 };
}

/// A dim (toward `dim_color`) and a transparency applied to a picture after resampling, as a canvas item's are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub dim: f32,
    pub dim_color: [u8; 3],
    pub transparency: f32,
}

impl Look {
    /// Apply the look to a straight-alpha sRGB pixel (as `canvas::Canvas::compose` does).
    pub fn apply(&self, px: &mut [u8; 4]) {
        if self.dim != 0.0 {
            for (c, &to) in px.iter_mut().zip(&self.dim_color) {
                *c = (f32::from(*c) * (1.0 - self.dim) + f32::from(to) * self.dim).round() as u8;
            }
        }
        if self.transparency != 0.0 {
            px[3] = (f32::from(px[3]) * (1.0 - self.transparency)).round() as u8;
        }
    }
}

/// A rectangle of output pixels: columns `x0..x1`, rows `y0..y1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl Rect {
    /// Whether every pixel of `other` is in this rectangle.
    pub fn contains(self, other: Rect) -> bool {
        self.x0 <= other.x0 && self.y0 <= other.y0 && other.x1 <= self.x1 && other.y1 <= self.y1
    }

    pub fn intersect(self, other: Rect) -> Option<Rect> {
        let r = Rect {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        };
        (r.x0 < r.x1 && r.y0 < r.y1).then_some(r)
    }

    /// The pixels of this rectangle outside `other`, as up to four rectangles that do not overlap (the rows above and
    /// below it, then the columns beside it).
    pub fn minus(self, other: Rect) -> Vec<Rect> {
        let Some(cut) = self.intersect(other) else { return vec![self] };
        let pieces = [
            Rect { y1: cut.y0, ..self },
            Rect { y0: cut.y1, ..self },
            Rect { y0: cut.y0, y1: cut.y1, x1: cut.x0, ..self },
            Rect { y0: cut.y0, y1: cut.y1, x0: cut.x1, ..self },
        ];
        pieces.into_iter().filter(|r| r.x0 < r.x1 && r.y0 < r.y1).collect()
    }
}

impl Camera {
    fn check(&self) -> anyhow::Result<()> {
        ensure!(self.zoom.is_finite() && self.zoom > 0.0, "camera zoom {} is not a positive number", self.zoom);
        ensure!(self.x.is_finite() && self.y.is_finite(), "camera position ({}, {}) is not finite", self.x, self.y);
        Ok(())
    }

    /// The camera's position in output pixels (`x * zoom`, `y * zoom`), snapped to whole pixels when it is within
    /// a rounding error of them: every output pixel's footprint is taken from it, so a camera moved by whole output
    /// pixels sees exactly what it saw, moved ([`Camera::shift_from`]).
    fn on_grid(&self) -> (f64, f64) {
        let snap = |v: f64| if (v - v.round()).abs() < 1e-6 { v.round() } else { v };
        (snap(self.x * self.zoom), snap(self.y * self.zoom))
    }

    /// The whole output pixels this camera is moved by from `before`: (0, 0) when it is `before`, else when it is
    /// that camera moved on the output pixel grid (the same size and zoom, both on whole output pixels); what
    /// `before` shot, shifted by them, is what this one shoots there.
    pub fn shift_from(&self, before: &Camera) -> Option<(i64, i64)> {
        if self == before {
            return Some((0, 0));
        }
        if (self.width, self.height, self.zoom) != (before.width, before.height, before.zoom) {
            return None;
        }
        let ((ax, ay), (bx, by)) = (self.on_grid(), before.on_grid());
        let whole = |v: f64| v == v.round();
        (whole(ax) && whole(ay) && whole(bx) && whole(by)).then_some(((ax - bx) as i64, (ay - by) as i64))
    }

    /// What the camera sees of the picture; transparent outside it.
    #[cfg(test)]
    fn shoot(&self, pyramid: &Pyramid) -> anyhow::Result<Image> {
        let mut out = Image::new(self.width, self.height);
        let all = Rect { x0: 0, y0: 0, x1: self.width, y1: self.height };
        self.shoot_onto_clipped(pyramid, Place::ORIGIN, &[], &mut out, all, default_threads())?;
        Ok(out)
    }

    /// The output pixels a picture of `size` placed at `place` covers, if any.
    pub fn covers(&self, size: (u32, u32), place: Place) -> Option<Rect> {
        let zoom = self.zoom * place.scale;
        let (cx, cy) = ((self.x - place.x) / place.scale, (self.y - place.y) / place.scale);
        let span = |c: f64, size: u32, limit: u32| -> (u32, u32) {
            let first = (-c * zoom).floor().max(0.0);
            let end = ((f64::from(size) - c) * zoom).ceil().min(f64::from(limit));
            if end <= first { (0, 0) } else { (first as u32, end as u32) }
        };
        let (x0, x1) = span(cx, size.0, self.width);
        let (y0, y1) = span(cy, size.1, self.height);
        (x0 < x1 && y0 < y1).then_some(Rect { x0, y0, x1, y1 })
    }

    /// The output pixels a picture of `size` placed at `place` covers whole (every one inside the picture, a margin
    /// of [`INSIDE_MARGIN`] output pixels kept from its edges for the zoomed-out levels' padded edges), if any: an
    /// opaque picture is opaque there.
    pub fn inside(&self, size: (u32, u32), place: Place) -> Option<Rect> {
        let zoom = self.zoom * place.scale;
        let (cx, cy) = ((self.x - place.x) / place.scale, (self.y - place.y) / place.scale);
        let span = |c: f64, size: u32, limit: u32| -> (u32, u32) {
            let first = ((-c * zoom).ceil() + INSIDE_MARGIN).max(0.0);
            let end = (((f64::from(size) - c) * zoom).floor() - INSIDE_MARGIN).min(f64::from(limit));
            if end <= first { (0, 0) } else { (first as u32, end as u32) }
        };
        let (x0, x1) = span(cx, size.0, self.width);
        let (y0, y1) = span(cy, size.1, self.height);
        (x0 < x1 && y0 < y1).then_some(Rect { x0, y0, x1, y1 })
    }

    /// Draw what the camera sees of a picture placed at `place`, with `looks` applied innermost first, over `out`
    /// (the camera's size), touching only the output pixels it covers inside `clip`, on up to `threads` threads.
    pub fn shoot_onto_clipped(
        &self,
        pyramid: &Pyramid,
        place: Place,
        looks: &[Look],
        out: &mut Image,
        clip: Rect,
        threads: usize,
    ) -> anyhow::Result<()> {
        self.check()?;
        ensure!((out.width, out.height) == (self.width, self.height), "the output is not the camera's size");
        if looks.iter().any(|l| l.transparency >= 1.0) {
            return Ok(());
        }
        let Some(Rect { x0: ox0, y0: oy0, x1: ox1, y1: oy1 }) =
            self.covers((pyramid.width(), pyramid.height()), place).and_then(|r| r.intersect(clip))
        else {
            return Ok(());
        };
        // The picture's own camera: its pixels per output pixel, and the picture point of an output pixel: (the
        // camera's place in output pixels + the pixel - the picture's place in output pixels) / zoom, so that a
        // camera moved by whole output pixels computes the same numbers for the same picture point.
        let zoom = self.zoom * place.scale;
        let (gx, gy) = self.on_grid();
        let (px, py) = (place.x * self.zoom, place.y * self.zoom);
        let footprint = 1.0 / zoom; // picture pixels per output pixel
        let level = if footprint > 1.0 { (footprint.log2().floor() as usize).min(pyramid.levels() - 1) } else { 0 };
        let scale = f64::from(1u32 << level);
        let src = pyramid.level(level);
        let step = footprint / scale;
        let columns: Vec<Vec<(u32, f32)>> =
            (ox0..ox1).map(|ox| taps(((gx + f64::from(ox)) - px) / zoom / scale, step, src.width)).collect();
        let row_bytes = self.width as usize * 4;
        let rows = (oy1 - oy0) as usize;
        let region = &mut out.rgba[oy0 as usize * row_bytes..oy1 as usize * row_bytes];
        let shade_rows = |first_row: usize, block: &mut [u8]| {
            for (r, line) in block.chunks_mut(row_bytes).enumerate() {
                let oy = f64::from(oy0) + (first_row + r) as f64;
                let taps_y = taps(((gy + oy) - py) / zoom / scale, step, src.height);
                let line = &mut line[ox0 as usize * 4..ox1 as usize * 4];
                for (px, cols) in line.as_chunks_mut::<4>().0.iter_mut().zip(&columns) {
                    let mut value = match (&taps_y[..], &cols[..]) {
                        // Inside one source pixel (zoomed in): that pixel, as the average of it alone gives.
                        (&[(sy, _)], &[(sx, _)]) if sx != u32::MAX && sy != u32::MAX => {
                            let p = src.pixel(sx, sy);
                            if p[3] == 0 { [0; 4] } else { p }
                        }
                        _ => {
                            let mut acc = Accumulator::default();
                            for &(sy, wy) in &taps_y {
                                for &(sx, wx) in cols {
                                    if sx == u32::MAX || sy == u32::MAX {
                                        acc.area += wx * wy;
                                    } else {
                                        acc.add(src.pixel(sx, sy), wx * wy);
                                    }
                                }
                            }
                            acc.finish()
                        }
                    };
                    for look in looks {
                        look.apply(&mut value);
                    }
                    crate::canvas::over(px, value);
                }
            }
        };
        // Threads pay off only on a large region (a whole screen), not on a sprite.
        let pixels = rows * (ox1 - ox0) as usize;
        let threads = if pixels < 1 << 16 { 1 } else { threads.max(1) };
        if threads == 1 {
            shade_rows(0, region);
            return Ok(());
        }
        let rows_per = rows.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (chunk, block) in region.chunks_mut(rows_per * row_bytes).enumerate() {
                let shade_rows = &shade_rows;
                scope.spawn(move || shade_rows(chunk * rows_per, block));
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture of distinct opaque colours with some transparent and half-transparent pixels.
    fn picture(w: u32, h: u32) -> Image {
        let mut image = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let a = match (x + 3 * y) % 7 {
                    0 => 0,
                    1 => 128,
                    _ => 255,
                };
                image.rgba[i..i + 4].copy_from_slice(&[(x * 37 % 256) as u8, (y * 91 % 256) as u8, ((x ^ y) * 13) as u8, a]);
            }
        }
        image
    }

    #[test]
    fn the_srgb_round_trip_is_exact() {
        for c in 0..=255u8 {
            assert_eq!(encode(TO_LINEAR[usize::from(c)]), c);
        }
    }

    #[test]
    fn shifts_between_cameras() {
        let c = Camera { x: 300.3, y: 200.7, zoom: 2.5, width: 640, height: 360 };
        assert_eq!(c.shift_from(&c), Some((0, 0)), "an unmoved camera off the grid reuses its shot");
        let on = Camera { x: 400.0 / 2.5, y: 900.0 / 2.5, ..c };
        let moved = Camera { x: 403.0 / 2.5, y: 898.0 / 2.5, ..on };
        assert_eq!(moved.shift_from(&on), Some((3, -2)));
        assert_eq!(c.shift_from(&on), None, "off the grid");
        assert_eq!(Camera { zoom: 3.0, ..moved }.shift_from(&on), None, "another zoom");
    }

    #[test]
    fn whole_number_zoom_is_nearest_neighbour() {
        let image = picture(23, 17);
        let pyramid = Pyramid::new(image.clone());
        for zoom in [1u32, 2, 3, 5] {
            for (x0, y0) in [(0i32, 0i32), (3, 2), (-4, -1)] {
                let camera =
                    Camera { x: f64::from(x0), y: f64::from(y0), zoom: f64::from(zoom), width: 61, height: 40 };
                let shot = camera.shoot(&pyramid).unwrap();
                for oy in 0..shot.height {
                    for ox in 0..shot.width {
                        let (sx, sy) = (x0 + (ox / zoom) as i32, y0 + (oy / zoom) as i32);
                        let want = if (0..23).contains(&sx) && (0..17).contains(&sy) {
                            let p = image.pixel(sx as u32, sy as u32);
                            if p[3] == 0 { [0; 4] } else { p }
                        } else {
                            [0; 4]
                        };
                        assert_eq!(shot.pixel(ox, oy), want, "zoom {zoom} at ({x0}, {y0}), output ({ox}, {oy})");
                    }
                }
            }
        }
    }

    #[test]
    fn zooming_out_averages_in_linear_light() {
        // A black and white checkerboard seen at half size is the linear mid-grey, sRGB 188, not 128.
        let mut image = Image::new(8, 8);
        for y in 0..8 {
            for x in 0..8 {
                let v = if (x + y) % 2 == 0 { 255 } else { 0 };
                let i = ((y * 8 + x) * 4) as usize;
                image.rgba[i..i + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        let pyramid = Pyramid::new(image);
        for zoom in [0.5, 0.25, 0.3, 0.125] {
            let shot = Camera { x: 0.0, y: 0.0, zoom, width: 1, height: 1 }.shoot(&pyramid).unwrap();
            assert_eq!(shot.pixel(0, 0), [188, 188, 188, 255], "zoom {zoom}");
        }
    }

    #[test]
    fn fractional_zoom_keeps_pixels_sharp() {
        // At 2.5x every output pixel inside one source pixel is exactly it; one on a boundary mixes two.
        let image = picture(10, 4);
        let pyramid = Pyramid::new(image.clone());
        let shot = Camera { x: 0.0, y: 0.0, zoom: 2.5, width: 25, height: 10 }.shoot(&pyramid).unwrap();
        let mut mixed = 0;
        for oy in 0..10 {
            for ox in 0..25 {
                let (x0, x1) = (f64::from(ox) / 2.5, f64::from(ox + 1) / 2.5);
                let (y0, y1) = (f64::from(oy) / 2.5, f64::from(oy + 1) / 2.5);
                if x0.floor() == (x1 - 1e-9).floor() && y0.floor() == (y1 - 1e-9).floor() {
                    let p = image.pixel(x0 as u32, y0 as u32);
                    assert_eq!(shot.pixel(ox, oy), if p[3] == 0 { [0; 4] } else { p }, "output ({ox}, {oy})");
                } else {
                    mixed += 1;
                }
            }
        }
        // 10 source columns over 25 outputs: 5 boundary columns; 4 rows over 10: 2 boundary rows.
        assert_eq!(mixed, 5 * 10 + 2 * 25 - 5 * 2);
    }

    #[test]
    fn half_covered_edges_are_half_transparent() {
        let mut image = Image::new(2, 2);
        image.rgba.chunks_exact_mut(4).for_each(|p| p.copy_from_slice(&[255, 0, 0, 255]));
        let pyramid = Pyramid::new(image);
        let shot = Camera { x: -0.5, y: 0.0, zoom: 1.0, width: 1, height: 1 }.shoot(&pyramid).unwrap();
        assert_eq!(shot.pixel(0, 0), [255, 0, 0, 128]);
    }
}

//! An NES controller drawn at any size, its buttons lit while held: a replay's inputs, frame by frame
//! (`video/DESIGN.md` "Scenes"). Drawn from shapes (rounded rectangles, discs) with every pixel's coverage measured
//! on a 4 x 4 grid, so its edges are smooth at any size; the picture of each set of held buttons is made once. With
//! the network's danger it has a tray below ([`Pad::with_danger`]): how likely Link is hit moving, attacking and
//! using his item, each way.

use crate::Image;
use crate::canvas::{Live, LiveFrame};
use crate::network::{Danger, Gauge};
use crate::text::Font;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// The controller byte's buttons (the replay's inputs; `crates/theater`'s overlay reads the same byte).
pub const A: u8 = 0x01;
pub const B: u8 = 0x02;
pub const SELECT: u8 = 0x04;
pub const START: u8 = 0x08;
pub const UP: u8 = 0x10;
pub const DOWN: u8 = 0x20;
pub const LEFT: u8 = 0x40;
pub const RIGHT: u8 = 0x80;

/// The pad's height for its width (the NES pad is about 12 x 5.3 cm).
pub const ASPECT: f32 = 0.44;

type Rgba = [u8; 4];

const BODY: Rgba = [198, 198, 204, 255];
const BODY_EDGE: Rgba = [150, 150, 158, 255];
const FACE: Rgba = [34, 34, 40, 255];
const STRIPE: Rgba = [150, 150, 158, 255];
const WELL: Rgba = [200, 200, 206, 255];
const DPAD_EDGE: Rgba = [104, 104, 114, 255];
const DPAD: Rgba = [62, 62, 70, 255];
const PILL: Rgba = [70, 70, 78, 255];
const RED: Rgba = [176, 30, 38, 255];
const LIT: Rgba = [255, 255, 255, 255];
const LIT_RED: Rgba = [255, 96, 96, 255];
const GLOW: Rgba = [255, 230, 120, 255];
/// The danger tray: its gap below the pad and its height, in the pad's units; the pad with it is this tall.
const TRAY_GAP: f32 = 0.012;
const TRAY: f32 = 0.36;
pub const DANGER_ASPECT: f32 = ASPECT + TRAY_GAP + TRAY;
/// The tray's title and its baseline down from the tray's top; the gauges' labels' baseline; both texts' size.
const TITLE: &str = "DANGER INDICATOR:";
const TITLE_Y: f32 = 0.065;
const LABEL_Y: f32 = 0.31;
const LABEL: f32 = 0.034;
/// The gauges' centres across the tray (move under the d-pad, attack, item) and down from its top. A gauge is a cross
/// of four tiles round a hub: a tile's size, the hub's, the gap between them, a tile's text's largest size.
const GAUGE_X: [f32; 3] = [0.185, 0.5, 0.815];
const GAUGE_Y: f32 = 0.175;
const TILE: (f32, f32) = (0.11, 0.05);
const HUB: f32 = 0.045;
const TILE_GAP: f32 = 0.004;
const TILE_TEXT: f32 = 0.026;
/// A tile's colour: masked (no choice that way), safe, and at its most dangerous; its text.
const MASKED: [u8; 3] = [44, 44, 52];
const SAFE: [u8; 3] = [70, 72, 86];
const HOT: [u8; 3] = [235, 45, 32];
const TILE_TEXT_COLOUR: [u8; 4] = [255, 255, 255, 255];
const MASKED_TEXT: [u8; 4] = [110, 110, 120, 255];
/// The danger (P(Link is hit)) at which a tile is as red as it gets.
const HOTTEST: f32 = 0.3;
/// Frames the gauges take to go from one decision's danger to the next one's.
const EASE: f32 = 6.0;

/// A shape in the pad's own units (its width is 1, its height [`ASPECT`]): a rounded rectangle (`radius` 0 a plain
/// one, half the smaller side a pill or a disc).
#[derive(Clone, Copy)]
struct Shape {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
}

impl Shape {
    const fn rect(x0: f32, y0: f32, x1: f32, y1: f32, radius: f32) -> Shape {
        Shape { x0, y0, x1, y1, radius }
    }

    const fn disc(cx: f32, cy: f32, r: f32) -> Shape {
        Shape { x0: cx - r, y0: cy - r, x1: cx + r, y1: cy + r, radius: r }
    }

    /// Grown by `d` on every side.
    fn grown(self, d: f32) -> Shape {
        Shape { x0: self.x0 - d, y0: self.y0 - d, x1: self.x1 + d, y1: self.y1 + d, radius: self.radius + d }
    }

    /// Whether the point is inside.
    fn holds(self, x: f32, y: f32) -> bool {
        let r = self.radius;
        let qx = (self.x0 + r - x).max(x - (self.x1 - r)).max(0.0);
        let qy = (self.y0 + r - y).max(y - (self.y1 - r)).max(0.0);
        (x >= self.x0 && x <= self.x1 && y >= self.y0 && y <= self.y1) && qx * qx + qy * qy <= r * r
    }
}

/// A part of the pad: its shapes (a d-pad arm is one rectangle, its hub belongs to no button), the button it lights
/// for, its colour idle and held.
struct Part {
    shapes: &'static [Shape],
    button: u8,
    idle: Rgba,
    held: Rgba,
}

const H: f32 = ASPECT;
/// The d-pad's centre and arm half-width.
const DX: f32 = 0.19;
const DY: f32 = 0.57 * H;
const ARM: f32 = 0.032;
const REACH: f32 = 0.095;

const PARTS: &[Part] = &[
    Part { shapes: &[Shape::rect(0.0, 0.0, 1.0, H, 0.045)], button: 0, idle: BODY_EDGE, held: BODY_EDGE },
    Part { shapes: &[Shape::rect(0.006, 0.006, 0.994, H - 0.006, 0.04)], button: 0, idle: BODY, held: BODY },
    Part { shapes: &[Shape::rect(0.035, 0.12 * H, 0.965, 0.92 * H, 0.02)], button: 0, idle: FACE, held: FACE },
    // The grey stripes behind SELECT and START.
    Part {
        shapes: &[
            Shape::rect(0.36, 0.30 * H, 0.64, 0.38 * H, 0.008),
            Shape::rect(0.36, 0.45 * H, 0.64, 0.53 * H, 0.008),
            Shape::rect(0.36, 0.60 * H, 0.64, 0.86 * H, 0.012),
        ],
        button: 0,
        idle: STRIPE,
        held: STRIPE,
    },
    // The d-pad: an edge round the cross, its hub, then each arm.
    Part {
        shapes: &[
            Shape::rect(DX - ARM - 0.006, DY - REACH - 0.006, DX + ARM + 0.006, DY + REACH + 0.006, 0.01),
            Shape::rect(DX - REACH - 0.006, DY - ARM - 0.006, DX + REACH + 0.006, DY + ARM + 0.006, 0.01),
        ],
        button: 0,
        idle: DPAD_EDGE,
        held: DPAD_EDGE,
    },
    Part { shapes: &[Shape::rect(DX - ARM, DY - ARM, DX + ARM, DY + ARM, 0.0)], button: 0, idle: DPAD, held: DPAD },
    Part { shapes: std::slice::from_ref(&ARMS[0]), button: UP, idle: DPAD, held: LIT },
    Part { shapes: std::slice::from_ref(&ARMS[1]), button: DOWN, idle: DPAD, held: LIT },
    Part { shapes: std::slice::from_ref(&ARMS[2]), button: LEFT, idle: DPAD, held: LIT },
    Part { shapes: std::slice::from_ref(&ARMS[3]), button: RIGHT, idle: DPAD, held: LIT },
    Part { shapes: &[Shape::rect(0.385, 0.66 * H, 0.475, 0.79 * H, 0.03)], button: SELECT, idle: PILL, held: LIT },
    Part { shapes: &[Shape::rect(0.525, 0.66 * H, 0.615, 0.79 * H, 0.03)], button: START, idle: PILL, held: LIT },
    // The light wells of B and A, then the buttons.
    Part {
        shapes: &[
            Shape::rect(0.685, 0.50 * H, 0.795, 0.86 * H, 0.012),
            Shape::rect(0.825, 0.50 * H, 0.935, 0.86 * H, 0.012),
        ],
        button: 0,
        idle: WELL,
        held: WELL,
    },
    Part { shapes: &[Shape::disc(0.74, 0.68 * H, 0.043)], button: B, idle: RED, held: LIT_RED },
    Part { shapes: &[Shape::disc(0.88, 0.68 * H, 0.043)], button: A, idle: RED, held: LIT_RED },
];

/// The d-pad's arms: up, down, left, right.
const ARMS: [Shape; 4] = [
    Shape::rect(DX - ARM, DY - REACH, DX + ARM, DY - ARM, 0.006),
    Shape::rect(DX - ARM, DY + ARM, DX + ARM, DY + REACH, 0.006),
    Shape::rect(DX - REACH, DY - ARM, DX - ARM, DY + ARM, 0.006),
    Shape::rect(DX + ARM, DY - ARM, DX + REACH, DY + ARM, 0.006),
];

/// The pad `width` pixels wide with `buttons` held: each held part ringed with a soft glow.
pub fn draw(width: u32, buttons: u8) -> Image {
    let height = (width as f32 * ASPECT).round().max(1.0) as u32;
    let mut image = Image::new(width, height);
    let unit = 1.0 / width as f32;
    const GRID: u32 = 4;
    let (glow_d, glow_alpha) = (0.012, 0.55);
    for py in 0..height {
        for px in 0..width {
            let mut acc = [0.0f32; 4];
            for sy in 0..GRID {
                for sx in 0..GRID {
                    let x = (px as f32 + (sx as f32 + 0.5) / GRID as f32) * unit;
                    let y = (py as f32 + (sy as f32 + 0.5) / GRID as f32) * unit;
                    let mut color: Option<([f32; 3], f32)> = None;
                    for part in PARTS {
                        let held = part.button != 0 && buttons & part.button != 0;
                        if held && part.shapes.iter().any(|s| s.grown(glow_d).holds(x, y)) {
                            color = Some(mix(color, GLOW, glow_alpha));
                        }
                        if part.shapes.iter().any(|s| s.holds(x, y)) {
                            color = Some(mix(color, if held { part.held } else { part.idle }, 1.0));
                        }
                    }
                    if let Some((rgb, a)) = color {
                        for c in 0..3 {
                            acc[c] += rgb[c] * a;
                        }
                        acc[3] += a;
                    }
                }
            }
            let samples = (GRID * GRID) as f32;
            if acc[3] > 0.0 {
                let i = ((py * width + px) * 4) as usize;
                for c in 0..3 {
                    image.rgba[i + c] = (acc[c] / acc[3]).round().clamp(0.0, 255.0) as u8;
                }
                image.rgba[i + 3] = (acc[3] / samples * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    image
}

/// `over` drawn onto `under` (straight alpha) with `alpha`.
fn mix(under: Option<([f32; 3], f32)>, over: Rgba, alpha: f32) -> ([f32; 3], f32) {
    let rgb = [f32::from(over[0]), f32::from(over[1]), f32::from(over[2])];
    match under {
        None => (rgb, alpha),
        Some((u, ua)) => {
            let a = alpha + ua * (1.0 - alpha);
            let blend = |c: usize| (rgb[c] * alpha + u[c] * ua * (1.0 - alpha)) / a;
            ([blend(0), blend(1), blend(2)], a)
        }
    }
}

/// A replay's controller, frame by frame: frame `t` shows the buttons held on replay frame `frames[t]` (none past its
/// end), the pad `width` canvas pixels wide, drawn `detail` times finer (sharp beside a game scaled up); with the
/// network's danger ([`Pad::with_danger`]) a tray below the pad shows how likely Link is hit moving, attacking and
/// using his B item, each way.
#[derive(Debug)]
pub struct Pad {
    inputs: Arc<[u8]>,
    frames: Arc<[u32]>,
    width: u32,
    detail: u32,
    /// The pad (and the tray's plate) with each set of buttons held.
    drawn: Mutex<HashMap<u8, Arc<Image>>>,
    danger: Option<Tray>,
}

/// The danger tray's decisions (their frames increasing) and its labels' font.
#[derive(Debug)]
struct Tray {
    decisions: Vec<Danger>,
    font: Arc<Font>,
}

/// Each gauge arrow's direction: up, down, left, right (the actions' N, S, W, E).
const WAYS: [(f32, f32); 4] = [(0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)];

impl Pad {
    pub fn new(inputs: Vec<u8>, frames: Arc<[u32]>, width: u32, detail: u32) -> Pad {
        let (width, detail) = (width.max(1), detail.max(1));
        Pad { inputs: inputs.into(), frames, width, detail, drawn: Mutex::new(HashMap::new()), danger: None }
    }

    /// The controller of a replay (the file's `bytes`) on the replay frames `frames` (one a frame of its own).
    pub fn of_replay(bytes: &[u8], frames: Arc<[u32]>, width: u32, detail: u32) -> anyhow::Result<Pad> {
        Ok(Pad::new(replay::Replay::parse(bytes.to_vec())?.inputs(), frames, width, detail))
    }

    /// This pad with a tray below it ([`DANGER_ASPECT`] of its width tall in all): three gauges (moving under the
    /// d-pad, attacking, the B item), each an arrow a way from grey (safe) to red (as hot as it gets at
    /// [`HOTTEST`]), dark where that is no choice, labelled in `font`. From each of `decisions` (frames increasing)
    /// the gauges go to its danger over [`EASE`] frames.
    pub fn with_danger(mut self, decisions: Vec<Danger>, font: Arc<Font>) -> Pad {
        self.danger = Some(Tray { decisions, font });
        self
    }

    /// The buttons held on frame `t`.
    pub fn buttons(&self, t: u64) -> u8 {
        let shown = usize::try_from(t).ok().and_then(|t| self.frames.get(t));
        shown.and_then(|&f| self.inputs.get(f as usize)).copied().unwrap_or(0)
    }

    /// The gauges on frame `t`: the last decision's, eased in from the one before (None without danger or before
    /// the first decision). A way that was no choice before or is none now is not eased.
    pub fn gauges(&self, t: u64) -> Option<[Gauge; 3]> {
        let tray = self.danger.as_ref()?;
        let &f = usize::try_from(t).ok().and_then(|t| self.frames.get(t))?;
        let i = tray.decisions.partition_point(|d| d.frame <= f).checked_sub(1)?;
        let now = tray.decisions[i];
        let Some(before) = i.checked_sub(1).map(|j| tray.decisions[j]) else { return Some(now.gauges) };
        let s = ((f - now.frame) as f32 / EASE).min(1.0);
        let ease = |a: Option<f32>, b: Option<f32>| match (a, b) {
            (Some(a), Some(b)) => Some(a + (b - a) * s),
            (_, b) => b,
        };
        Some(std::array::from_fn(|g| {
            let (a, b) = (before.gauges[g], now.gauges[g]);
            if a.kind != b.kind {
                return b;
            }
            let ways = std::array::from_fn(|w| ease(a.ways[w], b.ways[w]));
            Gauge { kind: b.kind, ways, whole: ease(a.whole, b.whole) }
        }))
    }

    /// The picture's width, in its own pixels.
    fn pixels(&self) -> u32 {
        self.width * self.detail
    }

    /// The picture's height for its width `w`: the pad's, with the tray's below it with danger.
    fn tall(&self, w: u32) -> u32 {
        if self.danger.is_some() { (w as f32 * DANGER_ASPECT).round().max(1.0) as u32 } else { height(w) }
    }

    /// The pad with `buttons` held, and the tray's empty plate below it with danger: made once a set of buttons.
    fn base(&self, buttons: u8) -> Arc<Image> {
        if let Some(image) = self.drawn.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&buttons) {
            return Arc::clone(image);
        }
        // Drawn outside the lock: other threads keep reading the pictures already made.
        let pad = draw(self.pixels(), buttons);
        let image = if self.danger.is_some() {
            let mut image = Image::new(pad.width, self.tall(pad.width));
            image.rgba[..pad.rgba.len()].copy_from_slice(&pad.rgba);
            let top = ASPECT + TRAY_GAP;
            let plate = [
                (Shape::rect(0.0, top, 1.0, top + TRAY, 0.045), BODY_EDGE),
                (Shape::rect(0.006, top + 0.006, 0.994, top + TRAY - 0.006, 0.04), BODY),
                (Shape::rect(0.035, top + 0.02, 0.965, top + TRAY - 0.02, 0.02), FACE),
            ];
            for (shape, colour) in plate {
                let bounds = (shape.x0, shape.y0, shape.x1, shape.y1);
                let rgb = [colour[0], colour[1], colour[2]];
                paint(&mut image, bounds, rgb, 1.0, |x, y| f32::from(u8::from(shape.holds(x, y))));
            }
            image
        } else {
            pad
        };
        let mut drawn = self.drawn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(drawn.entry(buttons).or_insert(Arc::new(image)))
    }
}

/// The tray's title and gauges drawn on `image` (the pad with its plate), in `font`. Each tile shows its way's
/// P(Link is hit) in percent, each on its own (four dangerous ways all read high), "--" where that is no choice.
fn draw_gauges(image: &mut Image, gauges: &[Gauge; 3], font: &Font) {
    let top = ASPECT + TRAY_GAP;
    let w = image.width as f32;
    let px = LABEL * w;
    let title_x = (0.5 - font.width(TITLE, px) / w / 2.0) * w;
    font.draw(image, TITLE, px, title_x, (top + TITLE_Y) * w, [232, 196, 104, 255]);
    let cy = top + GAUGE_Y;
    for (gauge, &cx) in gauges.iter().zip(&GAUGE_X) {
        let (tw, th) = TILE;
        let reach_x = HUB / 2.0 + TILE_GAP + tw / 2.0;
        let reach_y = HUB / 2.0 + TILE_GAP + th / 2.0;
        for (&(vx, vy), p) in WAYS.iter().zip(gauge.ways) {
            let centre = (cx + vx * reach_x, cy + vy * reach_y);
            let text = p.map_or_else(|| "--".to_owned(), |p| format!("{:.0}%", p * 100.0));
            tile(image, centre, TILE, p, &text, font);
        }
        // The hub: dark, or the danger of a kind with no direction (the recorder).
        let hub = gauge.whole.map(|p| format!("{:.0}%", p * 100.0)).unwrap_or_default();
        tile(image, (cx, cy), (HUB, HUB), gauge.whole, &hub, font);
        let (name, colour) = match gauge.kind {
            Some(kind) => (kind.name(), [220, 220, 228, 255]),
            None => ("ITEM", [96, 96, 108, 255]),
        };
        let size = LABEL.min(0.28 / name.len() as f32) * w;
        font.draw(image, name, size, cx * w - font.width(name, size) / 2.0, (top + LABEL_Y) * w, colour);
    }
}

/// How red a danger makes a tile, 0 to 1 (None: no choice).
fn heat(p: Option<f32>) -> Option<f32> {
    p.map(|p| (p / HOTTEST).clamp(0.0, 1.0).powf(0.6))
}

/// A tile's colour for a danger: grey to red by its heat, dark where it is no choice.
fn heat_colour(p: Option<f32>) -> [u8; 3] {
    let Some(h) = heat(p) else { return MASKED };
    std::array::from_fn(|k| (f32::from(SAFE[k]) + (f32::from(HOT[k]) - f32::from(SAFE[k])) * h).round() as u8)
}

/// One tile of a gauge, `size` (width, height) at `centre`, coloured by the danger `p`, `text` written in its middle.
fn tile(image: &mut Image, centre: (f32, f32), size: (f32, f32), p: Option<f32>, text: &str, font: &Font) {
    let (hw, hh) = (size.0 / 2.0, size.1 / 2.0);
    let shape = Shape::rect(centre.0 - hw, centre.1 - hh, centre.0 + hw, centre.1 + hh, 0.008);
    let bounds = (shape.x0, shape.y0, shape.x1, shape.y1);
    paint(image, bounds, heat_colour(p), 1.0, |x, y| f32::from(u8::from(shape.holds(x, y))));
    if text.is_empty() {
        return;
    }
    let w = image.width as f32;
    let px = TILE_TEXT.min((size.0 - 0.012) / text.len() as f32) * w;
    let colour = if p.is_some() { TILE_TEXT_COLOUR } else { MASKED_TEXT };
    let baseline = centre.1 * w + font.ascent(px) / 2.0;
    font.draw(image, text, px, centre.0 * w - font.width(text, px) / 2.0, baseline, colour);
}

/// `colour` laid over `image` at up to `alpha`, weighted by `cover(x, y)` (0 to 1) at 4 x 4 samples a pixel within
/// `bounds` (x0, y0, x1, y1), all in the pad's units (the image's width is 1).
fn paint(
    image: &mut Image,
    bounds: (f32, f32, f32, f32),
    colour: [u8; 3],
    alpha: f32,
    cover: impl Fn(f32, f32) -> f32,
) {
    const GRID: u32 = 4;
    let w = image.width as f32;
    let pixel = |v: f32| v.max(0.0) as u32;
    let (x0, y0) = (pixel((bounds.0 * w).floor()), pixel((bounds.1 * w).floor()));
    let (x1, y1) = (pixel((bounds.2 * w).ceil()).min(image.width), pixel((bounds.3 * w).ceil()).min(image.height));
    for py in y0..y1 {
        for px in x0..x1 {
            let mut c = 0.0;
            for sy in 0..GRID {
                for sx in 0..GRID {
                    let x = (px as f32 + (sx as f32 + 0.5) / GRID as f32) / w;
                    let y = (py as f32 + (sy as f32 + 0.5) / GRID as f32) / w;
                    c += cover(x, y);
                }
            }
            let a = alpha * c / (GRID * GRID) as f32;
            if a <= 0.0 {
                continue;
            }
            let i = ((py * image.width + px) * 4) as usize;
            let p = &mut image.rgba[i..i + 4];
            let under = f32::from(p[3]) / 255.0;
            let out = a + under * (1.0 - a);
            for k in 0..3 {
                p[k] = ((f32::from(colour[k]) * a + f32::from(p[k]) * under * (1.0 - a)) / out).round() as u8;
            }
            p[3] = (out * 255.0).round() as u8;
        }
    }
}

/// A pad's height for its `width`.
pub fn height(width: u32) -> u32 {
    (width as f32 * ASPECT).round().max(1.0) as u32
}

impl Live for Pad {
    fn size(&self) -> (u32, u32) {
        (self.width, self.tall(self.width))
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        let base = self.base(self.buttons(t));
        let Some(tray) = &self.danger else { return Ok(Some(LiveFrame { image: base, x: 0, y: 0 })) };
        // Before the first decision: the gauges' names, every way dark.
        let unknown = |kind| Gauge { kind, ..Gauge::default() };
        let gauges = self.gauges(t).unwrap_or([
            unknown(Some(zelda::enums::ActionKind::Move)),
            unknown(Some(zelda::enums::ActionKind::Sword)),
            unknown(None),
        ]);
        let mut image = (*base).clone();
        draw_gauges(&mut image, &gauges, &tray.font);
        Ok(Some(LiveFrame { image: Arc::new(image), x: 0, y: 0 }))
    }

    fn place(&self, _t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
        Ok(Some((0, 0, self.pixels(), self.tall(self.pixels()))))
    }

    fn in_order(&self) -> bool {
        false
    }

    fn detail(&self) -> u32 {
        self.detail
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visits::Timeline;

    /// The colour at a point of the pad, in its own units.
    fn at(image: &Image, x: f32, y: f32) -> [u8; 4] {
        image.pixel((x * image.width as f32) as u32, (y * image.width as f32) as u32)
    }

    #[test]
    fn a_held_button_is_lit_and_the_others_are_not() {
        let idle = draw(400, 0);
        let held = draw(400, A | UP);
        assert_eq!((idle.width, idle.height), (400, 176));
        assert_eq!(at(&idle, 0.88, 0.68 * H), RED);
        assert_eq!(at(&held, 0.88, 0.68 * H), LIT_RED);
        assert_eq!(at(&held, DX, DY - 0.07), LIT);
        assert_eq!(at(&idle, DX, DY - 0.07), DPAD);
        assert_eq!(at(&held, 0.74, 0.68 * H), RED, "B is not held");
        assert_eq!(at(&held, DX, DY + 0.07), DPAD, "nor is down");
        assert_eq!(at(&idle, 0.0005, 0.0005)[3], 0, "the corners are cut");
    }

    #[test]
    fn the_pad_follows_the_replay_frame_by_frame() {
        let pad = Pad::new(vec![0, A, B, START], Timeline::every(1, 4).frames().into(), 100, 1);
        assert_eq!([pad.buttons(0), pad.buttons(1), pad.buttons(2), pad.buttons(3)], [A, B, START, 0]);
        // With a frame left out (menuing), the pad skips its buttons with the picture.
        let menuing = crate::visits::MENUING;
        let menus = Timeline::new(&[0, 0, menuing, 0], 1, menuing);
        let skipping = Pad::new(vec![0, A, B, START], menus.frames().into(), 100, 1);
        assert_eq!([skipping.buttons(0), skipping.buttons(1), skipping.buttons(2)], [A, START, 0]);
        let (a, b) = (pad.at(0).unwrap().unwrap(), pad.at(1).unwrap().unwrap());
        assert!(a.image.rgba != b.image.rgba);
        assert!(Arc::ptr_eq(&a.image, &pad.at(0).unwrap().unwrap().image), "a set of buttons is drawn once");
    }

    /// A pad drawn finer than its canvas lies on the canvas at its size and, shot at its detail, is its picture pixel
    /// for pixel.
    #[test]
    fn a_finer_pad_is_its_picture_at_its_detail() {
        use crate::camera::Camera;
        use crate::canvas::{Canvas, Content, Item};
        let pad = Arc::new(Pad::new(vec![A | LEFT], Timeline::every(0, 1).frames().into(), 50, 6));
        let mut canvas = Canvas::new(60, 30);
        canvas.add(Item::new("pad", Content::Live { key: "pad".into(), live: pad }, 4, 2)).unwrap();
        let stage = crate::stage::Stage::new(&canvas).unwrap();
        let shot = stage.shoot(&Camera { x: 4.0, y: 2.0, zoom: 6.0, width: 300, height: 132 }, 0).unwrap();
        assert!(shot == draw(300, A | LEFT));
        let composed = canvas.compose(0).unwrap().image;
        assert_eq!(composed.pixel(4 + 44, 2 + 15)[3], 255, "composed at the canvas's size, A where it is");
    }

    /// The tray under the pad: each tile red by its danger, grey when safe, dark where it is no choice; from a
    /// decision the gauges ease to its danger over EASE frames.
    #[test]
    fn the_tray_shows_each_ways_danger() {
        use zelda::enums::ActionKind;
        let Some(rom) = test_rom::bytes().and_then(|b| zcore::Rom::from_ines(&b).ok()) else { return };
        let gauge = |kind, ways| Gauge { kind: Some(kind), ways, whole: None };
        let decision = |frame, up| Danger {
            frame,
            gauges: [
                gauge(ActionKind::Move, [Some(up), Some(0.0), None, Some(0.0)]),
                gauge(ActionKind::Sword, [Some(0.0); 4]),
                Gauge::default(),
            ],
        };
        let pad = Pad::new(vec![0; 40], Timeline::every(0, 40).frames().into(), 400, 1)
            .with_danger(vec![decision(2, HOTTEST), decision(20, 0.0)], Arc::new(Font::game(rom.prg())));
        assert_eq!(pad.size(), (400, (400.0 * DANGER_ASPECT).round() as u32));
        // Each move tile's colour, at its left edge (clear of its number).
        let cy = ASPECT + TRAY_GAP + GAUGE_Y;
        let reach = (HUB / 2.0 + TILE_GAP + TILE.0 / 2.0, HUB / 2.0 + TILE_GAP + TILE.1 / 2.0);
        let way = |t: u64, (vx, vy): (f32, f32)| {
            let (x, y) = (GAUGE_X[0] + vx * reach.0 - TILE.0 / 2.0 + 0.006, cy + vy * reach.1);
            at(&pad.at(t).unwrap().unwrap().image, x, y)
        };
        let colour = |c: [u8; 3]| [c[0], c[1], c[2], 255];
        assert_eq!(way(1, WAYS[0]), colour(MASKED), "no decision yet");
        let hot = way(2 + EASE as u64, WAYS[0]);
        assert!(hot[0] > 230 && hot[1] < 90, "up is red: {hot:?}");
        assert_eq!(way(2 + EASE as u64, WAYS[1]), colour(SAFE), "down is safe");
        assert_eq!(way(2 + EASE as u64, WAYS[2]), colour(MASKED), "left is no choice");
        let half = pad.gauges(20 + EASE as u64 / 2).unwrap()[0].ways[0].unwrap();
        assert!((half - HOTTEST / 2.0).abs() < 1e-6, "eased half way: {half}");
    }
}

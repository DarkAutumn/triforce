//! An NES controller drawn at any size, its buttons lit while held: a replay's inputs, frame by frame
//! (`video/DESIGN.md` "Scenes"). Drawn from shapes (rounded rectangles, discs) with every pixel's coverage measured
//! on a 4 x 4 grid, so its edges are smooth at any size; the picture of each set of held buttons is made once.

use crate::Image;
use crate::canvas::{Live, LiveFrame};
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
/// The heat of a dangerous direction over its d-pad arm, at its strongest alpha ([`Pad::with_danger`]).
const HEAT: Rgba = [235, 36, 30, 255];
const HEAT_ALPHA: f32 = 0.85;
/// The danger (P(Link is hit)) at which an arm is as hot as it gets.
const HOTTEST: f32 = 0.6;
/// Frames an arm's heat takes to go from one decision's danger to the next one's.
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
/// end), the pad `width` canvas pixels wide, drawn `detail` times finer (sharp beside a game scaled up); with a
/// danger ([`Pad::with_danger`]) each d-pad arm heats up red by the danger the network saw in moving that way.
#[derive(Debug)]
pub struct Pad {
    inputs: Arc<[u8]>,
    frames: Arc<[u32]>,
    width: u32,
    detail: u32,
    drawn: Mutex<HashMap<u8, Arc<Image>>>,
    /// Each decision's replay frame and its danger up, down, left, right (`crate::network::move_danger`).
    danger: Vec<(u32, [f32; 4])>,
    /// Each arm's coverage of every pixel of the picture, made with the first heat.
    arms: std::sync::OnceLock<[Vec<f32>; 4]>,
}

impl Pad {
    pub fn new(inputs: Vec<u8>, frames: Arc<[u32]>, width: u32, detail: u32) -> Pad {
        let (width, detail) = (width.max(1), detail.max(1));
        Pad {
            inputs: inputs.into(),
            frames,
            width,
            detail,
            drawn: Mutex::new(HashMap::new()),
            danger: Vec::new(),
            arms: std::sync::OnceLock::new(),
        }
    }

    /// The controller of a replay (the file's `bytes`) on the replay frames `frames` (one a frame of its own).
    pub fn of_replay(bytes: &[u8], frames: Arc<[u32]>, width: u32, detail: u32) -> anyhow::Result<Pad> {
        Ok(Pad::new(replay::Replay::parse(bytes.to_vec())?.inputs(), frames, width, detail))
    }

    /// This pad with the danger of each decision (its replay frame, increasing, and the danger of moving up, down,
    /// left, right) heating the d-pad's arms: from each decision the heat goes to its danger over [`EASE`] frames.
    pub fn with_danger(mut self, danger: Vec<(u32, [f32; 4])>) -> Pad {
        self.danger = danger;
        self
    }

    /// The buttons held on frame `t`.
    pub fn buttons(&self, t: u64) -> u8 {
        let shown = usize::try_from(t).ok().and_then(|t| self.frames.get(t));
        shown.and_then(|&f| self.inputs.get(f as usize)).copied().unwrap_or(0)
    }

    /// The danger each arm shows on frame `t`: the last decision's, eased in from the one before.
    pub fn heat(&self, t: u64) -> [f32; 4] {
        let Some(&f) = usize::try_from(t).ok().and_then(|t| self.frames.get(t)) else { return [0.0; 4] };
        let Some(i) = self.danger.partition_point(|(d, _)| *d <= f).checked_sub(1) else { return [0.0; 4] };
        let (at, now) = self.danger[i];
        let before = i.checked_sub(1).map_or([0.0; 4], |j| self.danger[j].1);
        let s = ((f - at) as f32 / EASE).min(1.0);
        std::array::from_fn(|a| before[a] + (now[a] - before[a]) * s)
    }

    /// The picture's width, in its own pixels.
    fn pixels(&self) -> u32 {
        self.width * self.detail
    }

    /// `image` (the pad) with each arm tinted by its heat.
    fn heated(&self, image: &Image, heat: [f32; 4]) -> Image {
        let arms = self.arms.get_or_init(|| arm_coverage(image.width, image.height));
        let mut out = image.clone();
        for (coverage, h) in arms.iter().zip(heat) {
            let alpha = (h / HOTTEST).clamp(0.0, 1.0) * HEAT_ALPHA;
            if alpha <= 0.0 {
                continue;
            }
            for (p, &c) in out.rgba.as_chunks_mut::<4>().0.iter_mut().zip(coverage) {
                let a = alpha * c;
                if a > 0.0 {
                    for k in 0..3 {
                        p[k] = (f32::from(p[k]) * (1.0 - a) + f32::from(HEAT[k]) * a).round() as u8;
                    }
                }
            }
        }
        out
    }
}

/// Each d-pad arm's coverage of every pixel of a pad `width` x `height` (4 x 4 samples a pixel).
fn arm_coverage(width: u32, height: u32) -> [Vec<f32>; 4] {
    const GRID: u32 = 4;
    let unit = 1.0 / width as f32;
    std::array::from_fn(|a| {
        let mut out = vec![0.0f32; (width * height) as usize];
        for py in 0..height {
            for px in 0..width {
                let mut hit = 0;
                for sy in 0..GRID {
                    for sx in 0..GRID {
                        let x = (px as f32 + (sx as f32 + 0.5) / GRID as f32) * unit;
                        let y = (py as f32 + (sy as f32 + 0.5) / GRID as f32) * unit;
                        hit += u32::from(ARMS[a].holds(x, y));
                    }
                }
                out[(py * width + px) as usize] = hit as f32 / (GRID * GRID) as f32;
            }
        }
        out
    })
}

/// A pad's height for its `width`.
pub fn height(width: u32) -> u32 {
    (width as f32 * ASPECT).round().max(1.0) as u32
}

impl Live for Pad {
    fn size(&self) -> (u32, u32) {
        (self.width, height(self.width))
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        let buttons = self.buttons(t);
        let kept = self.drawn.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&buttons).cloned();
        let image = match kept {
            Some(image) => image,
            None => {
                // Drawn outside the lock: other threads keep reading the pictures already made.
                let image = Arc::new(draw(self.pixels(), buttons));
                let mut drawn = self.drawn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                Arc::clone(drawn.entry(buttons).or_insert(image))
            }
        };
        let heat = self.heat(t);
        let image = if heat.iter().any(|&h| h > 0.0) { Arc::new(self.heated(&image, heat)) } else { image };
        Ok(Some(LiveFrame { image, x: 0, y: 0 }))
    }

    fn place(&self, _t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
        Ok(Some((0, 0, self.pixels(), height(self.pixels()))))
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

    /// Up's arm heats as the network sees danger going up, eased in over EASE frames; the other arms stay cold.
    #[test]
    fn danger_heats_its_arm() {
        let pad = Pad::new(vec![0; 12], Timeline::every(0, 12).frames().into(), 400, 1)
            .with_danger(vec![(2, [HOTTEST, 0.0, 0.0, 0.0])]);
        let up = |t: u64| at(&pad.at(t).unwrap().unwrap().image, DX, DY - 0.07);
        let down = |t: u64| at(&pad.at(t).unwrap().unwrap().image, DX, DY + 0.07);
        assert_eq!(up(1), DPAD, "no decision yet");
        let (half, hot) = (up(2 + EASE as u64 / 2), up(2 + EASE as u64));
        assert!(half[0] > DPAD[0] && half[0] < hot[0], "eased: {half:?} between {DPAD:?} and {hot:?}");
        assert!(hot[0] > 180 && hot[1] < 80, "hot is red: {hot:?}");
        assert_eq!(down(2 + EASE as u64), DPAD);
    }
}

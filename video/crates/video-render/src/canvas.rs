//! Canvases (`video/DESIGN.md` "The model"): N renders, animations and/or canvases, each placed with x, y, a
//! whole-number scale and z, each visible or not and with a dim (fade toward a colour) and a transparency, both in
//! [0, 1]. Composing at a frame draws the visible items lowest z first (equal z in the order added),
//! nearest-neighbour, straight-alpha "over"; what lies outside the canvas is clipped. A canvas holds its children by
//! value (`Arc`), so it can never contain itself.

use crate::{Image, Render, RoomPlacement};
use anyhow::{bail, ensure};
use std::sync::Arc;

/// One picture of an animation and how many frames (1/60 s) it shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimationFrame {
    pub duration: u32,
    pub render: Render,
}

/// A render that changes over time: its frames, looped. Every frame has the same size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Animation {
    pub frames: Vec<AnimationFrame>,
}

impl Animation {
    /// The loop's length in frames.
    pub fn period(&self) -> u64 {
        self.frames.iter().map(|f| u64::from(f.duration)).sum()
    }

    /// The picture at frame `t` (looped).
    pub fn at(&self, t: u64) -> &Render {
        let period = self.period().max(1);
        let mut left = t % period;
        for frame in &self.frames {
            if left < u64::from(frame.duration) {
                return &frame.render;
            }
            left -= u64::from(frame.duration);
        }
        &self.frames.last().expect("an animation has frames").render
    }
}

/// A render drawn when it is asked for, frame by frame (a replay played on the emulator): at frame `t` a picture and
/// where its top-left sits in the render's own area, or nothing at all that frame.
pub trait Live: Send + Sync + std::fmt::Debug {
    /// The area it draws in, in the pixels of the canvas it lies on (a picture moving over the world: the world's
    /// size).
    fn size(&self) -> (u32, u32);
    /// The picture at frame `t`, None when it draws nothing.
    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>>;
    /// Where frame `t`'s picture is, (x, y, width, height), without drawing it when that is cheaper (a camera skips
    /// what it does not see).
    fn place(&self, t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
        Ok(self.at(t)?.map(|f| (f.x, f.y, f.image.width, f.image.height)))
    }
    /// Whether its frames must be asked for in order (a replay played on the emulator); false: any frame at any time,
    /// from any thread, so frames of a stage holding it can be rendered side by side.
    fn in_order(&self) -> bool {
        true
    }
    /// Whether its picture at frame `t` is opaque over its whole area (it hides what is under it).
    fn opaque(&self, _t: u64) -> bool {
        false
    }
    /// Its pictures' pixels per canvas pixel: drawn this much finer than the canvas it lies on (a controller or text
    /// kept sharp beside a game scaled up). `at`'s and `place`'s positions and sizes count its own pixels.
    fn detail(&self) -> u32 {
        1
    }
}

/// One frame of a [`Live`] render.
#[derive(Clone, Debug)]
pub struct LiveFrame {
    pub image: Arc<Image>,
    /// Its top-left corner in the live render's area.
    pub x: i32,
    pub y: i32,
}

/// What an item draws.
#[derive(Clone, Debug)]
pub enum Content {
    /// A render, with the key of its durable artifact (`assets::Assets::render_key`).
    Render { key: String, render: Arc<Render> },
    /// An animation, with the key of its durable artifact.
    Animation { key: String, animation: Arc<Animation> },
    /// A live render, with what identifies it (a replay's file hash and mode).
    Live { key: String, live: Arc<dyn Live> },
    Canvas(Arc<Canvas>),
}

impl Content {
    /// Width and height in its own pixels.
    pub fn size(&self) -> (u32, u32) {
        match self {
            Content::Render { render, .. } => (render.image.width, render.image.height),
            Content::Animation { animation, .. } => {
                animation.frames.first().map_or((0, 0), |f| (f.render.image.width, f.render.image.height))
            }
            Content::Live { live, .. } => live.size(),
            Content::Canvas(canvas) => (canvas.width, canvas.height),
        }
    }

    /// Whether it changes with the frame.
    pub fn is_animated(&self) -> bool {
        match self {
            Content::Render { .. } => false,
            Content::Animation { animation, .. } => animation.frames.len() > 1,
            Content::Live { .. } => true,
            Content::Canvas(canvas) => canvas.is_animated(),
        }
    }
}

/// One thing on a canvas.
#[derive(Clone, Debug)]
pub struct Item {
    /// Unique within its canvas: what [`Canvas::item_mut`] and [`Canvas::focus`] find it by.
    pub name: String,
    pub content: Content,
    /// Top-left corner on the canvas, in canvas pixels.
    pub x: i32,
    pub y: i32,
    /// Whole-number nearest-neighbour scale, 1 or more.
    pub scale: u32,
    pub z: i32,
    /// Drawn at all (a layer switched off is not drawn and its rooms are not listed).
    pub visible: bool,
    /// 0 drawn as it is, 1 all `dim_color`.
    pub dim: f32,
    pub dim_color: [u8; 3],
    /// 0 opaque as it is, 1 invisible.
    pub transparency: f32,
    /// Drawn only from frame `.0` up to (not including) frame `.1`; None: always.
    pub during: Option<(u64, u64)>,
    /// How fast the animations in it run (at any depth), against the canvas's frames: at frame `t` they show their
    /// picture of frame `floor(t * animation_speed)`. 1 is the game's own speed; 0.5 half. Live renders (replays)
    /// and `during` keep the canvas's frames.
    pub animation_speed: f64,
}

impl Item {
    /// A content at (x, y), scale 1, z 0, visible, no dim, no transparency, always drawn.
    pub fn new(name: impl Into<String>, content: Content, x: i32, y: i32) -> Item {
        Item {
            name: name.into(),
            content,
            x,
            y,
            scale: 1,
            z: 0,
            visible: true,
            dim: 0.0,
            dim_color: [0, 0, 0],
            transparency: 0.0,
            during: None,
            animation_speed: 1.0,
        }
    }

    /// Refuses a scale below 1, a dim or transparency outside [0, 1], an empty `during` and an animation speed that
    /// is not above 0.
    pub fn check(&self) -> anyhow::Result<()> {
        ensure!(self.scale >= 1, "item {}: scale {} is not a whole number of 1 or more", self.name, self.scale);
        ensure!((0.0..=1.0).contains(&self.dim), "item {}: dim {} is not in [0, 1]", self.name, self.dim);
        ensure!(
            (0.0..=1.0).contains(&self.transparency),
            "item {}: transparency {} is not in [0, 1]",
            self.name,
            self.transparency
        );
        if let Some((from, until)) = self.during {
            ensure!(from < until, "item {}: shown from frame {from} until {until}, which is never", self.name);
        }
        ensure!(
            self.animation_speed.is_finite() && self.animation_speed > 0.0,
            "item {}: animation speed {} is not above 0",
            self.name,
            self.animation_speed
        );
        Ok(())
    }

    /// Whether it is drawn at frame `t` (visible, and inside `during`).
    pub fn shown_at(&self, t: u64) -> bool {
        self.visible && self.during.is_none_or(|(from, until)| (from..until).contains(&t))
    }

    /// Whether what it draws changes with the frame: its content moves, or it comes and goes.
    pub fn changes(&self) -> bool {
        self.during.is_some() || self.content.is_animated()
    }
}

/// A canvas: its size and its items.
#[derive(Clone, Debug)]
pub struct Canvas {
    pub width: u32,
    pub height: u32,
    pub items: Vec<Item>,
}

impl Canvas {
    pub fn new(width: u32, height: u32) -> Canvas {
        Canvas { width, height, items: Vec::new() }
    }

    /// Add an item; its name must be new on this canvas.
    pub fn add(&mut self, item: Item) -> anyhow::Result<()> {
        ensure!(self.items.iter().all(|i| i.name != item.name), "the canvas already has an item {}", item.name);
        item.check()?;
        self.items.push(item);
        Ok(())
    }

    /// The item at `path`: an item's name, or names through nested canvases joined by `/` (`dungeon5/enemies`).
    pub fn item(&self, path: &str) -> anyhow::Result<&Item> {
        let (name, rest) = match path.split_once('/') {
            Some((name, rest)) => (name, Some(rest)),
            None => (path, None),
        };
        let Some(item) = self.items.iter().find(|i| i.name == name) else {
            let names: Vec<&str> = self.items.iter().map(|i| i.name.as_str()).collect();
            bail!("the canvas has no item {name}; it has: {}", names.join(", "));
        };
        let Some(rest) = rest else { return Ok(item) };
        match &item.content {
            Content::Canvas(child) => child.item(rest),
            _ => bail!("item {name} is not a canvas, so {path} names nothing"),
        }
    }

    /// The item at `path`, to change ([`Canvas::item`]). A nested canvas shared with another holder is copied first
    /// (`Arc::make_mut`).
    pub fn item_mut(&mut self, path: &str) -> anyhow::Result<&mut Item> {
        let (name, rest) = match path.split_once('/') {
            Some((name, rest)) => (name, Some(rest)),
            None => (path, None),
        };
        let names: Vec<String> = self.items.iter().map(|i| i.name.clone()).collect();
        let Some(item) = self.items.iter_mut().find(|i| i.name == name) else {
            bail!("the canvas has no item {name}; it has: {}", names.join(", "));
        };
        let Some(rest) = rest else { return Ok(item) };
        match &mut item.content {
            Content::Canvas(child) => Arc::make_mut(child).item_mut(rest),
            _ => bail!("item {name} is not a canvas, so {path} names nothing"),
        }
    }

    /// Everything but the items at `paths` (and the canvases on the way to them) dimmed by `dim` and made
    /// `transparency` see-through; the items at `paths` drawn as they are. At each canvas on the way, the items off
    /// every path get the look.
    pub fn focus(&mut self, paths: &[&str], dim: f32, transparency: f32) -> anyhow::Result<()> {
        ensure!(!paths.is_empty(), "focus on nothing");
        ensure!((0.0..=1.0).contains(&dim), "dim {dim} is not in [0, 1]");
        ensure!((0.0..=1.0).contains(&transparency), "transparency {transparency} is not in [0, 1]");
        for path in paths {
            self.item(path)?;
        }
        for item in &mut self.items {
            let below: Vec<&str> = paths
                .iter()
                .filter_map(|p| match p.split_once('/') {
                    Some((name, rest)) if name == item.name => Some(rest),
                    _ => None,
                })
                .collect();
            let on_path = paths.iter().any(|p| p.split('/').next() == Some(item.name.as_str()));
            let target = paths.iter().any(|p| *p == item.name);
            item.dim = if on_path { 0.0 } else { dim };
            item.transparency = if on_path { 0.0 } else { transparency };
            if on_path
                && !target
                && !below.is_empty()
                && let Content::Canvas(child) = &mut item.content
            {
                Arc::make_mut(child).focus(&below, dim, transparency)?;
            }
            item.check()?;
        }
        Ok(())
    }

    /// Whether any visible item changes with the frame.
    pub fn is_animated(&self) -> bool {
        self.items.iter().any(|i| i.visible && i.changes())
    }

    /// Every room of the visible renders, where it lands on this canvas (as `compose(0)` lists them, without drawing).
    pub fn compose_rooms(&self) -> Vec<RoomPlacement> {
        let mut order: Vec<&Item> = self.items.iter().filter(|i| i.shown_at(0)).collect();
        order.sort_by_key(|i| i.z);
        let mut out = Vec::new();
        for item in order {
            let rooms = match &item.content {
                Content::Render { render, .. } => render.rooms.clone(),
                Content::Animation { animation, .. } => animation.at(0).rooms.clone(),
                Content::Live { .. } => Vec::new(),
                Content::Canvas(canvas) => canvas.compose_rooms(),
            };
            for room in rooms {
                let (x, y) = (item.x + (room.x * item.scale) as i32, item.y + (room.y * item.scale) as i32);
                if x >= 0 && y >= 0 {
                    out.push(RoomPlacement { x: x as u32, y: y as u32, ..room });
                }
            }
        }
        out
    }

    /// The canvas drawn at frame `t`: its picture and every room of its visible renders where it lands (rooms of
    /// items scaled or placed partly outside the canvas included as they fall).
    pub fn compose(&self, t: u64) -> anyhow::Result<Render> {
        self.compose_at(t, 1.0)
    }

    /// [`Canvas::compose`] inside items whose animation speeds multiply to `speed`.
    fn compose_at(&self, t: u64, speed: f64) -> anyhow::Result<Render> {
        let mut out = Render { image: Image::new(self.width, self.height), rooms: Vec::new() };
        let mut order: Vec<&Item> = self.items.iter().filter(|i| i.shown_at(t)).collect();
        order.sort_by_key(|i| i.z); // stable: equal z in the order added
        for item in order {
            item.check()?;
            let composed;
            let child: &Render = match &item.content {
                Content::Render { render, .. } => render,
                Content::Animation { animation, .. } => animation.at(animation_frame(t, speed * item.animation_speed)),
                Content::Live { live, .. } => {
                    if let Some(frame) = live.at(t)? {
                        let d = live.detail().max(1);
                        let image = if d == 1 { frame.image.as_ref().clone() } else { reduced(&frame.image, d) };
                        let mut at = item.clone();
                        at.x += frame.x.div_euclid(d as i32) * item.scale as i32;
                        at.y += frame.y.div_euclid(d as i32) * item.scale as i32;
                        draw(&mut out.image, &image, &at);
                    }
                    continue;
                }
                Content::Canvas(canvas) => {
                    composed = canvas.compose_at(t, speed * item.animation_speed)?;
                    &composed
                }
            };
            draw(&mut out.image, &child.image, item);
            for room in &child.rooms {
                let (x, y) = (item.x + (room.x * item.scale) as i32, item.y + (room.y * item.scale) as i32);
                if x >= 0 && y >= 0 {
                    out.rooms.push(RoomPlacement { x: x as u32, y: y as u32, ..*room });
                }
            }
        }
        Ok(out)
    }
}

/// The frame an animation shows at canvas frame `t` when it runs at `speed`.
pub fn animation_frame(t: u64, speed: f64) -> u64 {
    if speed == 1.0 { t } else { (t as f64 * speed).floor() as u64 }
}

/// `image` reduced `detail` times: each pixel the average of the `detail` x `detail` it covers (by alpha, straight
/// colours), a partly covered edge block counting its missing pixels as transparent.
fn reduced(image: &Image, detail: u32) -> Image {
    let (w, h) = (image.width.div_ceil(detail), image.height.div_ceil(detail));
    let mut out = Image::new(w, h);
    let area = (detail * detail) as f32;
    for y in 0..h {
        for x in 0..w {
            let (mut sum, mut alpha) = ([0.0f32; 3], 0.0f32);
            for sy in y * detail..((y + 1) * detail).min(image.height) {
                for sx in x * detail..((x + 1) * detail).min(image.width) {
                    let p = image.pixel(sx, sy);
                    let a = f32::from(p[3]);
                    for c in 0..3 {
                        sum[c] += f32::from(p[c]) * a;
                    }
                    alpha += a;
                }
            }
            if alpha > 0.0 {
                let i = ((y * w + x) * 4) as usize;
                for c in 0..3 {
                    out.rgba[i + c] = (sum[c] / alpha).round() as u8;
                }
                out.rgba[i + 3] = (alpha / area).round().min(255.0) as u8;
            }
        }
    }
    out
}

/// Draw `src` over `dst` as `item` places it.
fn draw(dst: &mut Image, src: &Image, item: &Item) {
    let scale = item.scale as i64;
    let (w, h) = (i64::from(src.width) * scale, i64::from(src.height) * scale);
    let x0 = i64::from(item.x).max(0);
    let y0 = i64::from(item.y).max(0);
    let x1 = (i64::from(item.x) + w).min(i64::from(dst.width));
    let y1 = (i64::from(item.y) + h).min(i64::from(dst.height));
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let keep = 1.0 - item.dim;
    let tint = item.dim_color.map(|c| f32::from(c) * item.dim);
    let opacity = 1.0 - item.transparency;
    let plain = item.dim == 0.0 && item.transparency == 0.0;
    for y in y0..y1 {
        let sy = ((y - i64::from(item.y)) / scale) as usize;
        let row = &src.rgba[sy * src.width as usize * 4..][..src.width as usize * 4];
        let out = &mut dst.rgba[(y as usize * dst.width as usize + x0 as usize) * 4..][..(x1 - x0) as usize * 4];
        for (i, px) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let sx = ((x0 + i as i64 - i64::from(item.x)) / scale) as usize;
            let mut s: [u8; 4] = row[sx * 4..sx * 4 + 4].try_into().expect("4 bytes");
            if !plain {
                for c in 0..3 {
                    s[c] = (f32::from(s[c]) * keep + tint[c]).round() as u8;
                }
                s[3] = (f32::from(s[3]) * opacity).round() as u8;
            }
            over(px, s);
        }
    }
}

/// Straight-alpha "over": exact for an opaque or invisible source.
pub(crate) fn over(dst: &mut [u8], src: [u8; 4]) {
    let sa = u32::from(src[3]);
    if sa == 0 {
        return;
    }
    if sa == 255 || dst[3] == 0 {
        dst.copy_from_slice(&src);
        return;
    }
    let da = u32::from(dst[3]) * (255 - sa); // destination weight, scaled by 255
    let oa = sa * 255 + da;
    for c in 0..3 {
        dst[c] = ((u32::from(src[c]) * sa * 255 + u32::from(dst[c]) * da + oa / 2) / oa) as u8;
    }
    dst[3] = ((oa + 127) / 255) as u8;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, rgba: [u8; 4]) -> Arc<Render> {
        let mut image = Image::new(w, h);
        image.rgba.chunks_exact_mut(4).for_each(|p| p.copy_from_slice(&rgba));
        Arc::new(Render { image, rooms: Vec::new() })
    }

    fn item(name: &str, render: Arc<Render>, x: i32, y: i32) -> Item {
        Item::new(name, Content::Render { key: name.into(), render }, x, y)
    }

    #[test]
    fn higher_z_draws_over_and_scale_repeats_pixels() {
        let mut canvas = Canvas::new(4, 2);
        let mut top = item("top", solid(1, 1, [10, 20, 30, 255]), 1, 0);
        top.scale = 2;
        top.z = 1;
        canvas.add(top).unwrap();
        canvas.add(item("bottom", solid(4, 2, [200, 0, 0, 255]), 0, 0)).unwrap();
        let image = canvas.compose(0).unwrap().image;
        assert_eq!(image.pixel(0, 0), [200, 0, 0, 255]);
        assert_eq!(image.pixel(1, 1), [10, 20, 30, 255]);
        assert_eq!(image.pixel(2, 0), [10, 20, 30, 255]);
        assert_eq!(image.pixel(3, 1), [200, 0, 0, 255]);
    }

    #[test]
    fn focus_dims_and_fades_everything_else() {
        let mut canvas = Canvas::new(2, 1);
        canvas.add(item("a", solid(1, 1, [100, 100, 100, 255]), 0, 0)).unwrap();
        canvas.add(item("b", solid(1, 1, [100, 100, 100, 255]), 1, 0)).unwrap();
        canvas.focus(&["b"], 0.5, 0.0).unwrap();
        let image = canvas.compose(0).unwrap().image;
        assert_eq!(image.pixel(0, 0), [50, 50, 50, 255]);
        assert_eq!(image.pixel(1, 0), [100, 100, 100, 255]);
        canvas.focus(&["b"], 0.0, 1.0).unwrap();
        assert_eq!(canvas.compose(0).unwrap().image.pixel(0, 0), [0, 0, 0, 0]);
        canvas.focus(&["b"], 0.0, 0.5).unwrap();
        assert_eq!(canvas.compose(0).unwrap().image.pixel(0, 0), [100, 100, 100, 128]);
        assert!(canvas.focus(&["c"], 0.5, 0.0).is_err());
        assert!(canvas.focus(&["b"], 1.5, 0.0).is_err());
    }

    #[test]
    fn half_transparent_over_opaque_mixes() {
        let mut dst = [0u8, 0, 200, 255];
        over(&mut dst, [200, 0, 0, 128]);
        assert_eq!(dst, [100, 0, 100, 255]);
    }

    #[test]
    fn an_item_shown_for_a_time_is_drawn_only_then() {
        let mut canvas = Canvas::new(1, 1);
        let mut timed = item("timed", solid(1, 1, [10, 20, 30, 255]), 0, 0);
        timed.during = Some((5, 8));
        canvas.add(timed).unwrap();
        assert!(canvas.is_animated());
        for (t, drawn) in [(0, false), (4, false), (5, true), (7, true), (8, false)] {
            assert_eq!(canvas.compose(t).unwrap().image.pixel(0, 0)[3] == 255, drawn, "frame {t}");
        }
        let mut never = item("never", solid(1, 1, [0; 4]), 0, 0);
        never.during = Some((3, 3));
        assert!(canvas.add(never).is_err());
    }

    #[test]
    fn a_refused_focus_changes_nothing() {
        let mut canvas = Canvas::new(2, 1);
        canvas.add(item("a", solid(1, 1, [100, 100, 100, 255]), 0, 0)).unwrap();
        canvas.add(item("b", solid(1, 1, [100, 100, 100, 255]), 1, 0)).unwrap();
        let before = canvas.compose(0).unwrap().image;
        assert!(canvas.focus(&["b"], 1.5, 0.0).is_err());
        assert!(canvas.focus(&["b"], 0.5, -0.1).is_err());
        assert!(canvas.compose(0).unwrap().image == before);
    }

    /// A two-picture animation (red 6 frames, blue 6) inside a canvas: at speed 0.5 each picture lasts 12 frames,
    /// and speeds multiply through nested canvases; a stage of it shoots what compose draws and loops in 24 frames.
    #[test]
    fn animation_speed_slows_the_animations_inside() {
        let frames = [[200, 0, 0, 255], [0, 0, 200, 255]]
            .map(|c| AnimationFrame { duration: 6, render: Render::clone(&solid(1, 1, c)) })
            .to_vec();
        let animation = Content::Animation { key: "a".into(), animation: Arc::new(Animation { frames }) };
        let mut inner = Canvas::new(1, 1);
        inner.add(Item::new("anim", animation, 0, 0)).unwrap();
        let mut slow = Item::new("inner", Content::Canvas(Arc::new(inner.clone())), 0, 0);
        slow.animation_speed = 0.5;
        let mut canvas = Canvas::new(1, 1);
        canvas.add(slow).unwrap();
        let red = |c: &Canvas, t| c.compose(t).unwrap().image.pixel(0, 0)[0] == 200;
        for (t, want) in [(0, true), (5, true), (6, true), (11, true), (12, false), (23, false), (24, true)] {
            assert_eq!(red(&canvas, t), want, "speed 0.5 frame {t}");
            assert_eq!(red(&inner, t), (t % 12) < 6, "speed 1 frame {t}");
        }
        let mut outer = Canvas::new(1, 1);
        let mut half_again = Item::new("canvas", Content::Canvas(Arc::new(canvas.clone())), 0, 0);
        half_again.animation_speed = 0.5;
        outer.add(half_again).unwrap();
        assert!(red(&outer, 23) && !red(&outer, 24), "0.5 x 0.5: 24 frames a picture");
        let stage = crate::stage::Stage::new(&canvas).unwrap();
        assert_eq!((stage.period, stage.live), (24, false));
        for t in 0..30 {
            let camera = crate::camera::Camera { x: 0.0, y: 0.0, zoom: 1.0, width: 1, height: 1 };
            assert!(stage.shoot(&camera, t).unwrap() == canvas.compose(t).unwrap().image, "frame {t}");
        }
        let mut zero = Item::new("zero", Content::Canvas(Arc::new(inner)), 0, 0);
        zero.animation_speed = 0.0;
        assert!(Canvas::new(1, 1).add(zero).is_err());
    }
}

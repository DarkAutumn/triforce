//! A stage: a canvas made ready for cameras at any frame (`video/DESIGN.md` "The model", phase 4 "fast").
//!
//! The canvas tree is cut into layers, in drawing order. A run of items that never change (rooms) is composed once
//! into one picture (the run's bounding box) with its pyramid; an animation (a monster) keeps one pyramid a frame; a
//! live render (a replay) draws its picture when a frame is asked for; a canvas that changes is opened up and its
//! own items cut the same way. A shot then resamples each layer through the camera onto the output, so a frame costs
//! one resampling of the screen plus the moving pieces in view, never a recomposition.
//!
//! Static items are composed together before resampling so that neighbouring rooms join without a seam at a
//! fractional zoom (two half-covered pixels drawn one over the other would not add up to an opaque one). An
//! animation or a live picture is resampled on its own. The looks (dim, transparency) of the items a layer lies in
//! are applied after resampling. Unlike `Canvas::compose`, a layer inside a smaller canvas is not clipped to that
//! canvas.

use crate::camera::{Camera, Look, Place, Pyramid, Rect, default_threads};
use crate::canvas::{Canvas, Content, Item, Live, animation_frame};
use crate::{Image, RoomPlacement};
use std::sync::{Arc, Mutex};

/// A live render's last two frames: each frame number with its picture's pyramid and offset (None: nothing drawn).
type LiveCache = Vec<(u64, Option<(Arc<Pyramid>, i32, i32)>)>;

/// Each layer's output pixels of one kind (covered, hidden), in drawing order.
type Reach = Vec<Option<Rect>>;

enum Picture {
    Still(Pyramid),
    /// An animation run at `speed` (the items it lies in, multiplied): at frame t it shows its frame
    /// `floor(t * speed)`.
    Frames { durations: Vec<u32>, period: u64, pyramids: Vec<Pyramid>, speed: f64 },
    Live { live: Arc<dyn Live>, last: Mutex<LiveCache> },
}

impl Picture {
    /// Which frame of an animation shows at `t` (0 for anything else).
    fn index(&self, t: u64) -> usize {
        let Picture::Frames { durations, period, speed, .. } = self else { return 0 };
        let mut left = animation_frame(t, *speed) % (*period).max(1);
        for (i, d) in durations.iter().enumerate() {
            if left < u64::from(*d) {
                return i;
            }
            left -= u64::from(*d);
        }
        durations.len() - 1
    }

    /// A live picture at `t` and its offset from the layer's place (in the layer's own pixels), if it draws. The two
    /// frames last asked for are kept: a shot asks for this frame and the last shot's once each.
    fn live_at(&self, t: u64) -> anyhow::Result<Option<(Arc<Pyramid>, i32, i32)>> {
        let Picture::Live { live, last } = self else { return Ok(None) };
        let mut cache = last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, picture)) = cache.iter().find(|(at, _)| *at == t) {
            return Ok(picture.clone());
        }
        let picture = live.at(t)?.map(|f| (Arc::new(Pyramid::of(f.image)), f.x, f.y));
        if cache.len() == 2 {
            cache.remove(0);
        }
        cache.push((t, picture.clone()));
        Ok(picture)
    }
}

struct Layer {
    picture: Picture,
    place: Place,
    /// Innermost first.
    looks: Vec<Look>,
    /// The frames it is drawn in (the items it lies in, intersected); None: always.
    during: Option<(u64, u64)>,
    /// No look makes it see-through, and every picture it draws is opaque over its whole area (a live render's: at
    /// the frames it says so): it hides what it covers.
    opaque: bool,
}

impl Layer {
    fn new(picture: Picture, place: Place, looks: Vec<Look>, during: Option<(u64, u64)>) -> Layer {
        let opaque = looks.iter().all(|l| l.transparency == 0.0)
            && match &picture {
                Picture::Still(p) => p.opaque(),
                Picture::Frames { pyramids, .. } => pyramids.iter().all(Pyramid::opaque),
                Picture::Live { .. } => true,
            };
        Layer { picture, place, looks, during, opaque }
    }

    fn shown(&self, t: u64) -> bool {
        self.during.is_none_or(|(from, until)| (from..until).contains(&t))
    }

    /// Draw the layer at `t` over `out`, only inside `clip`, on up to `threads` threads.
    fn shoot(&self, camera: &Camera, t: u64, out: &mut Image, clip: Rect, threads: usize) -> anyhow::Result<()> {
        if !self.shown(t) {
            return Ok(());
        }
        match &self.picture {
            Picture::Still(p) => camera.shoot_onto_clipped(p, self.place, &self.looks, out, clip, threads),
            Picture::Frames { pyramids, .. } => camera.shoot_onto_clipped(
                &pyramids[self.picture.index(t)],
                self.place,
                &self.looks,
                out,
                clip,
                threads,
            ),
            Picture::Live { live, .. } => {
                // A picture the camera does not see is not drawn (a live render may be costly to draw).
                let seen = live.place(t)?.and_then(|(x, y, w, h)| camera.covers((w, h), self.offset(x, y)));
                if !seen.is_some_and(|r| r.intersect(clip).is_some()) {
                    return Ok(());
                }
                match self.picture.live_at(t)? {
                    Some((p, x, y)) => {
                        camera.shoot_onto_clipped(&p, self.offset(x, y), &self.looks, out, clip, threads)
                    }
                    None => Ok(()),
                }
            }
        }
    }

    /// The place of a picture drawn `(x, y)` from the layer's top-left.
    fn offset(&self, x: i32, y: i32) -> Place {
        Place {
            x: self.place.x + f64::from(x) * self.place.scale,
            y: self.place.y + f64::from(y) * self.place.scale,
            scale: self.place.scale,
        }
    }

    /// The output pixels the layer covers at `t`.
    fn covers(&self, camera: &Camera, t: u64) -> anyhow::Result<Option<Rect>> {
        if !self.shown(t) {
            return Ok(None);
        }
        Ok(match &self.picture {
            Picture::Still(p) => camera.covers((p.width(), p.height()), self.place),
            Picture::Frames { pyramids, .. } => {
                let p = &pyramids[self.picture.index(t)];
                camera.covers((p.width(), p.height()), self.place)
            }
            Picture::Live { live, .. } => {
                live.place(t)?.and_then(|(x, y, w, h)| camera.covers((w, h), self.offset(x, y)))
            }
        })
    }

    /// The output pixels the layer hides at `t` (those it covers whole when it is opaque).
    fn hides(&self, camera: &Camera, t: u64) -> anyhow::Result<Option<Rect>> {
        if !self.opaque || !self.shown(t) {
            return Ok(None);
        }
        Ok(match &self.picture {
            Picture::Still(p) => camera.inside((p.width(), p.height()), self.place),
            Picture::Frames { pyramids, .. } => {
                let p = &pyramids[self.picture.index(t)];
                camera.inside((p.width(), p.height()), self.place)
            }
            Picture::Live { live, .. } if live.opaque(t) => {
                live.place(t)?.and_then(|(x, y, w, h)| camera.inside((w, h), self.offset(x, y)))
            }
            Picture::Live { .. } => None,
        })
    }

    /// Whether what it draws at `t` differs from what it drew at `before`.
    fn changed(&self, t: u64, before: u64) -> bool {
        let shown = self.shown(t);
        if shown != self.shown(before) {
            return true;
        }
        shown
            && match &self.picture {
                Picture::Still(_) => false,
                Picture::Frames { .. } => self.picture.index(t) != self.picture.index(before),
                Picture::Live { .. } => t != before,
            }
    }
}

/// A shot and what it was taken with, to take the next frame's from.
pub struct Shot {
    pub camera: Camera,
    pub t: u64,
    pub image: Image,
}

/// A canvas ready to shoot.
pub struct Stage {
    layers: Vec<Layer>,
    pub width: u32,
    pub height: u32,
    /// Every room of the visible renders, where it lands (the canvas's rooms at frame 0).
    pub rooms: Vec<RoomPlacement>,
    /// The frames after which every animation on the stage has looped together (1 when nothing moves; a live render
    /// and items shown for a time do not count: they never loop).
    pub period: u64,
    /// Whether something in it changes without a period: a live render (a replay), items shown for a time.
    pub live: bool,
    /// Whether its frames must be shot in order: a live render on it must be asked for its frames one after another
    /// (a replay played on the emulator). False: frames can be shot side by side.
    pub in_order: bool,
}

fn look_of(item: &Item) -> Option<Look> {
    (item.dim != 0.0 || item.transparency != 0.0).then_some(Look {
        dim: item.dim,
        dim_color: item.dim_color,
        transparency: item.transparency,
    })
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl Stage {
    /// Cut `canvas` into layers (static runs composed now).
    pub fn new(canvas: &Canvas) -> anyhow::Result<Stage> {
        let mut layers = Vec::new();
        cut(canvas, Place::ORIGIN, &[], None, 1.0, &mut layers)?;
        // An animation at a speed whose loop is not a whole number of frames never loops with the others.
        let mut endless = false;
        let period = layers.iter().fold(1u64, |p, l| match &l.picture {
            Picture::Frames { period, speed, .. } if *period > 0 => {
                let frames = *period as f64 / speed;
                if (frames - frames.round()).abs() > 1e-9 || frames.round() < 1.0 {
                    endless = true;
                    return p;
                }
                let frames = frames.round() as u64;
                p / gcd(p, frames) * frames
            }
            _ => p,
        });
        let live = endless || layers.iter().any(|l| l.during.is_some() || matches!(l.picture, Picture::Live { .. }));
        let in_order = layers.iter().any(|l| matches!(&l.picture, Picture::Live { live, .. } if live.in_order()));
        let (width, height, rooms) = (canvas.width, canvas.height, canvas.compose_rooms());
        Ok(Stage { layers, width, height, rooms, period, live, in_order })
    }

    /// A stage of one picture.
    pub fn of_image(image: Image, rooms: Vec<RoomPlacement>) -> Stage {
        let (width, height) = (image.width, image.height);
        Stage {
            layers: vec![Layer::new(Picture::Still(Pyramid::new(image)), Place::ORIGIN, Vec::new(), None)],
            width,
            height,
            rooms,
            period: 1,
            live: false,
            in_order: false,
        }
    }

    /// What `camera` sees at frame `t`.
    pub fn shoot(&self, camera: &Camera, t: u64) -> anyhow::Result<Image> {
        self.shoot_with(camera, t, default_threads())
    }

    /// What `camera` sees at frame `t`, each layer drawn on up to `threads` threads (1: on the calling thread only,
    /// for many frames shot side by side).
    pub fn shoot_with(&self, camera: &Camera, t: u64, threads: usize) -> anyhow::Result<Image> {
        let mut out = Image::new(camera.width, camera.height);
        let all = Rect { x0: 0, y0: 0, x1: camera.width, y1: camera.height };
        let (covers, hides) = self.reach(camera, t)?;
        for (layer, pieces) in self.layers.iter().zip(drawn(&covers, &hides, all)) {
            for piece in pieces {
                layer.shoot(camera, t, &mut out, piece, threads)?;
            }
        }
        Ok(out)
    }

    /// Each layer's output pixels at `t`: those it covers, and those it hides.
    fn reach(&self, camera: &Camera, t: u64) -> anyhow::Result<(Reach, Reach)> {
        let covers = self.layers.iter().map(|l| l.covers(camera, t)).collect::<Result<_, _>>()?;
        let hides = self.layers.iter().map(|l| l.hides(camera, t)).collect::<Result<_, _>>()?;
        Ok((covers, hides))
    }

    /// What `camera` sees at frame `t`, from the last shot when the camera has not moved or has moved by whole output
    /// pixels at the same zoom ([`Camera::shift_from`]: a camera following Link on whole pixels): the last picture is
    /// shifted, and only the output pixels it did not cover and those of the layers whose picture changed (where
    /// they were and where they are) are shot again, every layer clipped to each. The same picture as
    /// [`Stage::shoot`], at the cost of the pieces that move: the way to play a stage at 60 frames a second.
    pub fn shoot_after(&self, camera: &Camera, t: u64, last: Option<Shot>) -> anyhow::Result<Shot> {
        let Some((mut shot, (dx, dy))) = last.and_then(|s| camera.shift_from(&s.camera).map(|shift| (s, shift))) else {
            return Ok(Shot { camera: *camera, t, image: self.shoot(camera, t)? });
        };
        let (w, h) = (i64::from(camera.width), i64::from(camera.height));
        if dx.abs() >= w || dy.abs() >= h {
            return Ok(Shot { camera: *camera, t, image: self.shoot(camera, t)? });
        }
        if (dx, dy) == (0, 0) && shot.t == t {
            return Ok(shot);
        }
        let mut dirty = Vec::new();
        if (dx, dy) != (0, 0) {
            shift(&mut shot.image, dx, dy);
            shot.camera = *camera;
            // The pixels the last shot did not cover: a band of columns and a band of rows.
            let (w, h) = (camera.width, camera.height);
            let cols = |d: i64| if d > 0 { (w - d as u32, w) } else { (0, (-d) as u32) };
            let rows = |d: i64| if d > 0 { (h - d as u32, h) } else { (0, (-d) as u32) };
            if dx != 0 {
                let (x0, x1) = cols(dx);
                dirty.push(Rect { x0, y0: 0, x1, y1: h });
            }
            if dy != 0 {
                let (y0, y1) = rows(dy);
                dirty.push(Rect { x0: 0, y0, x1: w, y1 });
            }
        }
        for layer in self.layers.iter().filter(|l| l.changed(t, shot.t)) {
            let (before, now) = (layer.covers(camera, shot.t)?, layer.covers(camera, t)?);
            dirty.extend(before);
            if now != before {
                dirty.extend(now);
            }
        }
        let (covers, hides) = self.reach(camera, t)?;
        let row_bytes = camera.width as usize * 4;
        for rect in dirty {
            for y in rect.y0..rect.y1 {
                let at = y as usize * row_bytes;
                shot.image.rgba[at + rect.x0 as usize * 4..at + rect.x1 as usize * 4].fill(0);
            }
            for (layer, pieces) in self.layers.iter().zip(drawn(&covers, &hides, rect)) {
                for piece in pieces {
                    layer.shoot(camera, t, &mut shot.image, piece, default_threads())?;
                }
            }
        }
        shot.t = t;
        Ok(shot)
    }
}

/// Most pieces a layer is cut into around what is hidden above it: past this it is drawn in the pieces it has (more
/// drawing, the same picture).
const MOST_PIECES: usize = 16;

/// Where to draw each layer (drawing order) inside `clip`: the output pixels it covers there, less those an opaque
/// layer drawn after it hides (each layer's output pixels: those it `covers` and those it `hides`). An opaque layer
/// hides only the pixels it covers whole, so a picture the same size and place as the one above it (a room of one
/// exploded replay under the same room of another) is drawn only in the edge pixels the one above covers in part,
/// where it shows through; a layer hidden everywhere is not drawn at all. The pixels left out are all drawn over,
/// opaque, later: the picture is the same as drawing everything.
fn drawn(covers: &[Option<Rect>], hides: &[Option<Rect>], clip: Rect) -> Vec<Vec<Rect>> {
    let mut drawn = vec![Vec::new(); covers.len()];
    let mut above: Vec<Rect> = Vec::new();
    for i in (0..covers.len()).rev() {
        let Some(cover) = covers[i].and_then(|c| c.intersect(clip)) else { continue };
        let mut pieces = vec![cover];
        for hidden in &above {
            if pieces.len() > MOST_PIECES {
                break;
            }
            if pieces.iter().any(|p| p.intersect(*hidden).is_some()) {
                pieces = pieces.into_iter().flat_map(|p| p.minus(*hidden)).collect();
            }
        }
        if pieces.is_empty() {
            continue;
        }
        drawn[i] = pieces;
        above.extend(hides[i].and_then(|h| h.intersect(clip)));
    }
    drawn
}

/// Move `image` by (-dx, -dy) in place: the picture a camera moved by (dx, dy) output pixels sees of what it saw. The
/// bands moved in from outside keep stale pixels; the caller shoots them again.
fn shift(image: &mut Image, dx: i64, dy: i64) {
    let (w, h) = (i64::from(image.width), i64::from(image.height));
    let (x0, x1) = ((-dx).max(0), (w - dx).min(w)); // destination columns
    if x0 >= x1 {
        return;
    }
    let row_bytes = w as usize * 4;
    let n = (x1 - x0) as usize * 4;
    let rows = (-dy).max(0)..(h - dy).min(h);
    // Down the picture when rows come from below, up it when they come from above, so no source is overwritten first.
    let order: Box<dyn Iterator<Item = i64>> = if dy >= 0 { Box::new(rows) } else { Box::new(rows.rev()) };
    for y in order {
        let src = ((y + dy) as usize * row_bytes) + (x0 + dx) as usize * 4;
        let dst = y as usize * row_bytes + x0 as usize * 4;
        image.rgba.copy_within(src..src + n, dst);
    }
}

/// The bounding box (canvas pixels) of what items draw: x, y, width, height.
fn bounds(items: &[Item]) -> Option<(i32, i32, u32, u32)> {
    let mut b: Option<(i32, i32, i32, i32)> = None;
    for i in items {
        let (w, h) = i.content.size();
        let (x1, y1) = (i.x + (w * i.scale) as i32, i.y + (h * i.scale) as i32);
        b = Some(match b {
            None => (i.x, i.y, x1, y1),
            Some((a, c, d, e)) => (a.min(i.x), c.min(i.y), d.max(x1), e.max(y1)),
        });
    }
    b.filter(|(x0, y0, x1, y1)| x1 > x0 && y1 > y0).map(|(x0, y0, x1, y1)| (x0, y0, (x1 - x0) as u32, (y1 - y0) as u32))
}

/// The frames both `a` and `b` show (None: always); `Err` when they share none.
fn meet(a: Option<(u64, u64)>, b: Option<(u64, u64)>) -> Result<Option<(u64, u64)>, ()> {
    match (a, b) {
        (None, x) | (x, None) => Ok(x),
        (Some((a0, a1)), Some((b0, b1))) => {
            let (from, until) = (a0.max(b0), a1.min(b1));
            if from < until { Ok(Some((from, until))) } else { Err(()) }
        }
    }
}

/// Cut a canvas placed at `place` inside items with `outer` looks (innermost first), shown during `during`, its
/// animations run at `speed`, into layers.
fn cut(
    canvas: &Canvas,
    place: Place,
    outer: &[Look],
    during: Option<(u64, u64)>,
    speed: f64,
    layers: &mut Vec<Layer>,
) -> anyhow::Result<()> {
    let mut order: Vec<&Item> = canvas.items.iter().filter(|i| i.visible).collect();
    order.sort_by_key(|i| i.z);
    let mut run: Vec<Item> = Vec::new();
    // A run of static items composed into its bounding box (clipped to the canvas, as `compose` clips).
    let flush = |run: &mut Vec<Item>, layers: &mut Vec<Layer>| -> anyhow::Result<()> {
        let items = std::mem::take(run);
        let Some((x0, y0, w, h)) = bounds(&items) else { return Ok(()) };
        let (cx0, cy0) = (x0.max(0), y0.max(0));
        let (cx1, cy1) = ((x0 + w as i32).min(canvas.width as i32), (y0 + h as i32).min(canvas.height as i32));
        if cx1 <= cx0 || cy1 <= cy0 {
            return Ok(());
        }
        let mut flat = Canvas::new((cx1 - cx0) as u32, (cy1 - cy0) as u32);
        flat.items = items.into_iter().map(|mut i| {
            i.x -= cx0;
            i.y -= cy0;
            i
        }).collect();
        let image = flat.compose(0)?.image;
        let at = Place { x: place.x + f64::from(cx0) * place.scale, y: place.y + f64::from(cy0) * place.scale, ..place };
        layers.push(Layer::new(Picture::Still(Pyramid::new(image)), at, outer.to_vec(), during));
        Ok(())
    };
    for item in order {
        item.check()?;
        if !item.changes() {
            run.push(item.clone());
            continue;
        }
        flush(&mut run, layers)?;
        let Ok(during) = meet(during, item.during) else { continue };
        let child_place = Place {
            x: place.x + f64::from(item.x) * place.scale,
            y: place.y + f64::from(item.y) * place.scale,
            scale: place.scale * f64::from(item.scale),
        };
        let mut looks: Vec<Look> = look_of(item).into_iter().collect();
        looks.extend_from_slice(outer);
        let speed = speed * item.animation_speed;
        let picture = match &item.content {
            Content::Animation { animation, .. } => {
                let durations: Vec<u32> = animation.frames.iter().map(|f| f.duration).collect();
                let pyramids = animation.frames.iter().map(|f| Pyramid::new(f.render.image.clone())).collect();
                Picture::Frames { durations, period: animation.period(), pyramids, speed }
            }
            Content::Live { live, .. } => Picture::Live { live: Arc::clone(live), last: Mutex::new(Vec::new()) },
            Content::Canvas(child) => {
                cut(child, child_place, &looks, during, speed, layers)?;
                continue;
            }
            // A render only changes by coming and going.
            Content::Render { render, .. } => Picture::Still(Pyramid::new(render.image.clone())),
        };
        layers.push(Layer::new(picture, child_place, looks, during));
    }
    flush(&mut run, layers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Render;
    use crate::canvas::LiveFrame;

    /// A picture whose colours vary pixel by pixel (opaque, or half transparent where `half`).
    fn picture(w: u32, h: u32, seed: u32, half: bool) -> Image {
        let mut image = Image::new(w, h);
        for (i, px) in image.rgba.chunks_exact_mut(4).enumerate() {
            let v = (i as u32).wrapping_mul(2654435761).wrapping_add(seed);
            px.copy_from_slice(&[v as u8, (v >> 8) as u8, (v >> 16) as u8, if half && i % 3 == 0 { 128 } else { 255 }]);
        }
        image
    }

    /// A live render that walks a picture across its area, a pixel a frame, drawing nothing every seventh frame.
    #[derive(Debug)]
    struct Walker(Arc<Image>);

    impl Live for Walker {
        fn size(&self) -> (u32, u32) {
            (200, 120)
        }

        fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
            Ok((t % 7 != 6).then(|| LiveFrame { image: Arc::clone(&self.0), x: (t % 150) as i32, y: (t % 90) as i32 }))
        }
    }

    /// The viewer's main path: a background, a timed item, a live picture moving, and a camera following it on whole
    /// output pixels (and once off them): every shot from the last equals the full shot.
    #[test]
    fn shots_after_a_moving_live_picture_and_camera_are_full_shots() {
        let mut canvas = Canvas::new(200, 120);
        let background = Arc::new(Render { image: picture(200, 120, 1, false), rooms: Vec::new() });
        canvas.add(Item::new("background", Content::Render { key: "bg".into(), render: background }, 0, 0)).unwrap();
        let timed = Arc::new(Render { image: picture(30, 20, 2, true), rooms: Vec::new() });
        let mut item = Item::new("timed", Content::Render { key: "timed".into(), render: timed }, 50, 40);
        (item.z, item.during) = (1, Some((3, 9)));
        canvas.add(item).unwrap();
        let live = Walker(Arc::new(picture(24, 16, 3, true)));
        let mut item = Item::new("live", Content::Live { key: "live".into(), live: Arc::new(live) }, 0, 0);
        item.z = 2;
        canvas.add(item).unwrap();
        let stage = Stage::new(&canvas).unwrap();
        assert!(stage.live);
        for zoom in [3.0, 2.5, 0.75] {
            let mut last = None;
            for t in 0..24u64 {
                // On whole output pixels, following the picture; off them at frame 12.
                let off = if t == 12 { 0.3 } else { 0.0 };
                let (x, y) = (((t % 150) as f64 * zoom).round() / zoom + off, ((t % 90) as f64 * zoom).round() / zoom);
                let camera = Camera { x: x - 20.0, y: y - 10.0, zoom, width: 160, height: 90 };
                let shot = stage.shoot_after(&camera, t, last).unwrap();
                assert!(shot.image == stage.shoot(&camera, t).unwrap(), "zoom {zoom} frame {t}");
                last = Some(shot);
            }
        }
    }

    /// An opaque picture of an odd size moving a row a frame (a room of an exploded replay), said to be opaque or not.
    #[derive(Debug)]
    struct Cover(Arc<Image>, bool);

    impl Live for Cover {
        fn size(&self) -> (u32, u32) {
            (200, 120)
        }

        fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
            Ok(Some(LiveFrame { image: Arc::clone(&self.0), x: 30, y: 20 + (t % 5) as i32 }))
        }

        fn place(&self, t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
            Ok(Some((30, 20 + (t % 5) as i32, self.0.width, self.0.height)))
        }

        fn opaque(&self, _t: u64) -> bool {
            self.1
        }
    }

    /// What an opaque picture hides is not drawn: a picture hidden under it everywhere not at all, one the same size
    /// and place under it (a room of one exploded replay under another's) only in the edge pixels it shows through.
    /// The shots are the same as drawing everything, at any zoom (zoomed out, from the halvings) and from the last
    /// shot.
    #[test]
    fn what_an_opaque_picture_hides_is_not_drawn() {
        let stage = |opaque: bool| {
            let mut canvas = Canvas::new(200, 120);
            let background = Arc::new(Render { image: picture(200, 120, 1, false), rooms: Vec::new() });
            canvas.add(Item::new("background", Content::Render { key: "bg".into(), render: background }, 0, 0)).unwrap();
            let under = Arc::new(Render { image: picture(9, 7, 2, true), rooms: Vec::new() });
            let mut item = Item::new("under", Content::Render { key: "under".into(), render: under }, 60, 45);
            (item.z, item.during) = (1, Some((0, 100)));
            canvas.add(item).unwrap();
            let walker = Walker(Arc::new(picture(24, 16, 3, true)));
            let mut item = Item::new("walker", Content::Live { key: "walker".into(), live: Arc::new(walker) }, 0, 0);
            item.z = 1;
            canvas.add(item).unwrap();
            let twin = Cover(Arc::new(picture(75, 53, 5, false)), opaque);
            let mut item = Item::new("twin", Content::Live { key: "twin".into(), live: Arc::new(twin) }, 0, 0);
            item.z = 2;
            canvas.add(item).unwrap();
            let cover = Cover(Arc::new(picture(75, 53, 4, false)), opaque);
            let mut item = Item::new("cover", Content::Live { key: "cover".into(), live: Arc::new(cover) }, 0, 0);
            (item.z, item.dim) = (3, 0.5);
            canvas.add(item).unwrap();
            Stage::new(&canvas).unwrap()
        };
        let (hiding, all) = (stage(true), stage(false));
        let area = |r: &Rect| u64::from(r.x1 - r.x0) * u64::from(r.y1 - r.y0);
        let (mut hidden, mut twin_covered, mut twin_drawn) = (0, 0, 0);
        for zoom in [3.0, 1.7, 1.0, 0.767, 0.6, 0.31, 0.13] {
            for (i, t) in (0..10u64).enumerate() {
                let camera = Camera { x: 10.3 + i as f64 * 1.37, y: 5.7 - i as f64 * 0.91, zoom, width: 160, height: 90 };
                let shot = hiding.shoot(&camera, t).unwrap();
                assert!(shot == all.shoot(&camera, t).unwrap(), "zoom {zoom} frame {t}");
                let (covers, hides) = hiding.reach(&camera, t).unwrap();
                let whole = Rect { x0: 0, y0: 0, x1: camera.width, y1: camera.height };
                let drawn = drawn(&covers, &hides, whole);
                hidden += covers.iter().zip(&drawn).filter(|(c, d)| c.is_some() && d.is_empty()).count();
                // The twin is the layer under the cover (the last two layers).
                let twin = covers.len() - 2;
                twin_covered += covers[twin].map_or(0, |c| area(&c));
                twin_drawn += drawn[twin].iter().map(area).sum::<u64>();
            }
        }
        assert!(hidden > 0, "the cover hid nothing whole");
        assert!(twin_drawn > 0, "the twin shows through the cover's edges somewhere");
        assert!(twin_drawn * 5 < twin_covered, "the twin drawn {twin_drawn} of {twin_covered} pixels");
        let mut last = None;
        for t in 0..20u64 {
            let camera = Camera { x: f64::from(t as u32) / 2.0, y: 4.0, zoom: 2.0, width: 160, height: 90 };
            let shot = hiding.shoot_after(&camera, t, last).unwrap();
            assert!(shot.image == all.shoot(&camera, t).unwrap(), "frame {t} from the last shot");
            last = Some(shot);
        }
    }
}

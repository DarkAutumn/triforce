//! A stage: a canvas made ready for cameras at any frame (`video/DESIGN.md` "The model", phase 4 "fast").
//!
//! The canvas tree is cut into layers, in drawing order. A run of items that never change (rooms) is composed once
//! into one picture (the run's bounding box) with its pyramid; an animation (a monster) keeps one pyramid a frame; a
//! run of live renders (replays, an exploded replay's rooms) is composed when a frame is asked for, the part the
//! camera sees; a canvas that changes is opened up and its own items cut the same way. A shot then resamples each
//! layer through the camera onto the output, so a frame costs one resampling of the screen plus the moving pieces in
//! view.
//!
//! Pictures that meet are composed together before resampling, so that neighbouring rooms join without a seam at a
//! fractional zoom (two half-covered pixels drawn one over the other would not add up to an opaque one, and what is
//! under them would show through the edge): the static runs once, the live runs every frame. An animation is
//! resampled on its own. The looks (dim, transparency) of the items a layer lies in are applied after resampling.
//! Unlike `Canvas::compose`, a layer inside a smaller canvas is not clipped to that canvas.

use crate::camera::{Camera, Look, Place, Pyramid, Rect, default_threads};
use crate::canvas::{Canvas, Content, Item, Live, animation_frame, over};
use crate::{Image, RoomPlacement};
use std::sync::{Arc, Mutex};

/// A part of a live run in its own pixels: left, top, right, bottom.
type Area = (i32, i32, i32, i32);

/// A live run's last two pictures: each frame number and part with the picture composed there (None: nothing drawn).
type LiveCache = Vec<((u64, Area), Option<Arc<Pyramid>>)>;

/// The alignment of a live run's composed part: its pyramid's halvings line up with the whole run's (zoomed out to
/// 1/64), so that the part a camera sees is the same picture whichever part it is cut from.
const ALIGN: i32 = 64;

/// Each layer's output pixels it covers, in drawing order.
type Covers = Vec<Option<Rect>>;
/// Each layer's output pixels it hides, in drawing order.
type Hides = Vec<Vec<Rect>>;

/// A render of a live run and where its picture is drawn in the run's pixels: x, y, width, height.
type PlacedLive<'a> = (&'a Arc<dyn Live>, (i32, i32, u32, u32));

enum Picture {
    Still(Pyramid),
    /// An animation run at `speed` (the items it lies in, multiplied): at frame t it shows its frame
    /// `floor(t * speed)`.
    Frames { durations: Vec<u32>, period: u64, pyramids: Vec<Pyramid>, speed: f64 },
    /// Live renders composed together, the later over the earlier.
    Lives { lives: Vec<Arc<dyn Live>>, last: Mutex<LiveCache> },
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

    /// The live run's picture at `t` composed over `area` (in the run's own pixels), if anything draws there. A
    /// render under an opaque one that covers it whole is not asked for its picture. The two pictures last made are
    /// kept: a shot asks for its frame once a piece it draws.
    fn composed(&self, t: u64, area: Area) -> anyhow::Result<Option<Arc<Pyramid>>> {
        let Picture::Lives { lives, last } = self else { return Ok(None) };
        if let Some((_, picture)) =
            last.lock().unwrap_or_else(std::sync::PoisonError::into_inner).iter().find(|(at, _)| *at == (t, area))
        {
            return Ok(picture.clone());
        }
        let (ax0, ay0, ax1, ay1) = area;
        // From the top: what each render covers there, unless an opaque one above covers all of it.
        let mut above: Vec<Area> = Vec::new();
        let mut drawn = Vec::new();
        for live in lives.iter().rev() {
            let Some((x, y, w, h)) = live.place(t)? else { continue };
            let r = (x.max(ax0), y.max(ay0), (x + w as i32).min(ax1), (y + h as i32).min(ay1));
            if r.0 >= r.2 || r.1 >= r.3 || above.iter().any(|a| a.0 <= r.0 && a.1 <= r.1 && r.2 <= a.2 && r.3 <= a.3) {
                continue;
            }
            if live.opaque(t) {
                above.push((x, y, x + w as i32, y + h as i32));
            }
            drawn.push(live);
        }
        let picture = if drawn.is_empty() {
            None
        } else {
            let mut image = Image::new((ax1 - ax0) as u32, (ay1 - ay0) as u32);
            let width = image.width as usize;
            for live in drawn.into_iter().rev() {
                let Some(frame) = live.at(t)? else { continue };
                let src = &frame.image;
                let (fx, fy) = (frame.x - ax0, frame.y - ay0);
                let (x0, x1) = (fx.max(0), (fx + src.width as i32).min(ax1 - ax0));
                let (y0, y1) = (fy.max(0), (fy + src.height as i32).min(ay1 - ay0));
                if x0 >= x1 || y0 >= y1 {
                    continue;
                }
                let span = (x1 - x0) as usize * 4;
                for y in y0..y1 {
                    let s = ((y - fy) as usize * src.width as usize + (x0 - fx) as usize) * 4;
                    let d = (y as usize * width + x0 as usize) * 4;
                    let (from, to) = (&src.rgba[s..s + span], &mut image.rgba[d..d + span]);
                    for (dst, px) in to.as_chunks_mut::<4>().0.iter_mut().zip(from.as_chunks::<4>().0) {
                        match px[3] {
                            255 => *dst = *px,
                            0 => {}
                            _ => over(dst, *px),
                        }
                    }
                }
            }
            Some(Arc::new(Pyramid::new(image)))
        };
        let mut cache = last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.len() == 2 {
            cache.remove(0);
        }
        cache.push(((t, area), picture.clone()));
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
    /// No look makes it see-through, and every picture it draws is opaque over its whole area (a live run's: each
    /// render, at the frames it says so): it hides what it covers.
    opaque: bool,
}

impl Layer {
    fn new(picture: Picture, place: Place, looks: Vec<Look>, during: Option<(u64, u64)>) -> Layer {
        let opaque = looks.iter().all(|l| l.transparency == 0.0)
            && match &picture {
                Picture::Still(p) => p.opaque(),
                Picture::Frames { pyramids, .. } => pyramids.iter().all(Pyramid::opaque),
                Picture::Lives { .. } => true,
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
            Picture::Lives { .. } => {
                // Only the part the camera sees is composed (a live render may be costly to draw).
                let Some(area) = self.seen(camera, t)? else { return Ok(()) };
                match self.picture.composed(t, area)? {
                    Some(p) => {
                        camera.shoot_onto_clipped(&p, self.offset(area.0, area.1), &self.looks, out, clip, threads)
                    }
                    None => Ok(()),
                }
            }
        }
    }

    /// Each render of a live run that draws at `t`, where.
    fn lives_at(&self, t: u64) -> anyhow::Result<Vec<PlacedLive<'_>>> {
        let Picture::Lives { lives, .. } = &self.picture else { return Ok(Vec::new()) };
        let mut placed = Vec::with_capacity(lives.len());
        for live in lives {
            if let Some(place) = live.place(t)? {
                placed.push((live, place));
            }
        }
        Ok(placed)
    }

    /// The part of a live run to compose at `t` for `camera`: what the camera sees of the renders' pictures (a margin
    /// around it for the resampling), widened to [`ALIGN`].
    fn seen(&self, camera: &Camera, t: u64) -> anyhow::Result<Option<Area>> {
        let scale = self.place.scale;
        let zoom = camera.zoom * scale;
        let margin = (1.0 / zoom).ceil() + 1.0;
        let (vx, vy) = ((camera.x - self.place.x) / scale, (camera.y - self.place.y) / scale);
        let view = (
            (vx - margin).floor() as i32,
            (vy - margin).floor() as i32,
            (vx + f64::from(camera.width) / zoom + margin).ceil() as i32,
            (vy + f64::from(camera.height) / zoom + margin).ceil() as i32,
        );
        let mut seen: Option<Area> = None;
        for (_, (x, y, w, h)) in self.lives_at(t)? {
            let r = (x.max(view.0), y.max(view.1), (x + w as i32).min(view.2), (y + h as i32).min(view.3));
            if r.0 < r.2 && r.1 < r.3 {
                seen = Some(seen.map_or(r, |s| (s.0.min(r.0), s.1.min(r.1), s.2.max(r.2), s.3.max(r.3))));
            }
        }
        let (down, up) = (|v: i32| v.div_euclid(ALIGN) * ALIGN, |v: i32| (v + ALIGN - 1).div_euclid(ALIGN) * ALIGN);
        Ok(seen.map(|(x0, y0, x1, y1)| (down(x0), down(y0), up(x1), up(y1))))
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
            Picture::Lives { .. } => {
                let mut covers: Option<Rect> = None;
                for (_, (x, y, w, h)) in self.lives_at(t)? {
                    if let Some(r) = camera.covers((w, h), self.offset(x, y)) {
                        covers = Some(covers.map_or(r, |c| Rect {
                            x0: c.x0.min(r.x0),
                            y0: c.y0.min(r.y0),
                            x1: c.x1.max(r.x1),
                            y1: c.y1.max(r.y1),
                        }));
                    }
                }
                covers
            }
        })
    }

    /// The output pixels the layer hides at `t` (those it covers whole when it is opaque; a live run's: each opaque
    /// render's).
    fn hides(&self, camera: &Camera, t: u64) -> anyhow::Result<Vec<Rect>> {
        if !self.opaque || !self.shown(t) {
            return Ok(Vec::new());
        }
        Ok(match &self.picture {
            Picture::Still(p) => camera.inside((p.width(), p.height()), self.place).into_iter().collect(),
            Picture::Frames { pyramids, .. } => {
                let p = &pyramids[self.picture.index(t)];
                camera.inside((p.width(), p.height()), self.place).into_iter().collect()
            }
            Picture::Lives { .. } => self
                .lives_at(t)?
                .into_iter()
                .filter(|(live, _)| live.opaque(t))
                .filter_map(|(_, (x, y, w, h))| camera.inside((w, h), self.offset(x, y)))
                .collect(),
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
                Picture::Lives { .. } => t != before,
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
        let live = endless || layers.iter().any(|l| l.during.is_some() || matches!(l.picture, Picture::Lives { .. }));
        let in_order = layers
            .iter()
            .any(|l| matches!(&l.picture, Picture::Lives { lives, .. } if lives.iter().any(|live| live.in_order())));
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
    fn reach(&self, camera: &Camera, t: u64) -> anyhow::Result<(Covers, Hides)> {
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
fn drawn(covers: &[Option<Rect>], hides: &[Vec<Rect>], clip: Rect) -> Vec<Vec<Rect>> {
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
        above.extend(hides[i].iter().filter_map(|h| h.intersect(clip)));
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
            Content::Live { live, .. } => {
                // Its pictures are `detail` times finer than the canvas: its layer's pixels that much smaller.
                let place = Place { scale: child_place.scale / f64::from(live.detail().max(1)), ..child_place };
                // A live render next to another of the same place and looks (one exploded replay's rooms, two
                // exploded replays one over the other) joins its run: composed together, then resampled once.
                if let Some(Layer { picture: Picture::Lives { lives, .. }, place: at, looks: run, during: d, .. }) =
                    layers.last_mut()
                    && *at == place
                    && *run == looks
                    && *d == during
                {
                    lives.push(Arc::clone(live));
                    continue;
                }
                let picture = Picture::Lives { lives: vec![Arc::clone(live)], last: Mutex::new(Vec::new()) };
                layers.push(Layer::new(picture, place, looks, during));
                continue;
            }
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

    /// What an opaque picture hides is not drawn (layers under it everywhere not at all, others only where they show
    /// through), and the shots are the same as drawing everything, at any zoom (zoomed out, from the halvings) and
    /// from the last shot.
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
            // The twin joins the walker's run (same place, no look); the dimmed cover is a layer of its own.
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
        let mut hidden = 0;
        for zoom in [3.0, 1.7, 1.0, 0.767, 0.6, 0.31, 0.13] {
            for (i, t) in (0..10u64).enumerate() {
                let camera = Camera { x: 10.3 + i as f64 * 1.37, y: 5.7 - i as f64 * 0.91, zoom, width: 160, height: 90 };
                let shot = hiding.shoot(&camera, t).unwrap();
                assert!(shot == all.shoot(&camera, t).unwrap(), "zoom {zoom} frame {t}");
                let (covers, hides) = hiding.reach(&camera, t).unwrap();
                let whole = Rect { x0: 0, y0: 0, x1: camera.width, y1: camera.height };
                let drawn = drawn(&covers, &hides, whole);
                hidden += covers.iter().zip(&drawn).filter(|(c, d)| c.is_some() && d.is_empty()).count();
            }
        }
        assert!(hidden > 0, "the cover hid nothing whole");
        let mut last = None;
        for t in 0..20u64 {
            let camera = Camera { x: f64::from(t as u32) / 2.0, y: 4.0, zoom: 2.0, width: 160, height: 90 };
            let shot = hiding.shoot_after(&camera, t, last).unwrap();
            assert!(shot.image == all.shoot(&camera, t).unwrap(), "frame {t} from the last shot");
            last = Some(shot);
        }
    }

    /// A picture of `image` at `(x, y)`, opaque, counting the pictures it is asked for.
    #[derive(Debug)]
    struct Tile(Arc<Image>, i32, i32, std::sync::atomic::AtomicUsize);

    impl Tile {
        fn new(image: Image, x: i32, y: i32) -> Arc<Tile> {
            Arc::new(Tile(Arc::new(image), x, y, 0.into()))
        }

        fn asked(&self) -> usize {
            self.3.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl Live for Tile {
        fn size(&self) -> (u32, u32) {
            (200, 120)
        }

        fn at(&self, _t: u64) -> anyhow::Result<Option<LiveFrame>> {
            self.3.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(Some(LiveFrame { image: Arc::clone(&self.0), x: self.1, y: self.2 }))
        }

        fn place(&self, _t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
            Ok(Some((self.1, self.2, self.0.width, self.0.height)))
        }

        fn opaque(&self, _t: u64) -> bool {
            true
        }
    }

    fn stage_of(tiles: &[Arc<Tile>]) -> Stage {
        let mut canvas = Canvas::new(200, 120);
        for (i, tile) in tiles.iter().enumerate() {
            let live: Arc<dyn Live> = Arc::clone(tile) as Arc<dyn Live>;
            canvas.add(Item::new(format!("tile{i}"), Content::Live { key: format!("tile{i}"), live }, 0, 0)).unwrap();
        }
        Stage::new(&canvas).unwrap()
    }

    const ZOOMS: [f64; 6] = [2.3, 1.3, 0.767, 0.6, 0.31, 0.13];

    fn camera(zoom: f64) -> Camera {
        Camera { x: 3.37, y: 2.71, zoom, width: 160, height: 90 }
    }

    /// A render under an opaque one of its run that covers it whole (a room of the d2first explosion under the same
    /// room of the d3first one) is never asked for its picture, and shows nowhere, not even at the edges.
    #[test]
    fn a_render_hidden_in_its_run_is_not_drawn() {
        let under = Tile::new(picture(60, 40, 7, false), 20, 10);
        let over = Tile::new(picture(60, 40, 8, false), 20, 10);
        let both = stage_of(&[Arc::clone(&under), Arc::clone(&over)]);
        let alone = stage_of(&[Tile::new(picture(60, 40, 8, false), 20, 10)]);
        for zoom in ZOOMS {
            assert!(both.shoot(&camera(zoom), 0).unwrap() == alone.shoot(&camera(zoom), 0).unwrap(), "zoom {zoom}");
        }
        assert_eq!(under.asked(), 0);
        assert!(over.asked() > 0);
    }

    /// Renders that meet (neighbouring rooms) join without a seam at any zoom: the same shot as one render of both.
    #[test]
    fn renders_that_meet_join_without_a_seam() {
        let (left, right) = (picture(50, 40, 9, false), picture(50, 40, 10, false));
        let mut joined = Image::new(100, 40);
        for y in 0..40 {
            for x in 0..100 {
                let p = if x < 50 { left.pixel(x, y) } else { right.pixel(x - 50, y) };
                let i = ((y * 100 + x) * 4) as usize;
                joined.rgba[i..i + 4].copy_from_slice(&p);
            }
        }
        let two = stage_of(&[Tile::new(left, 21, 13), Tile::new(right, 71, 13)]);
        let one = stage_of(&[Tile::new(joined, 21, 13)]);
        for zoom in ZOOMS {
            let shot = two.shoot(&camera(zoom), 0).unwrap();
            assert!(shot == one.shoot(&camera(zoom), 0).unwrap(), "zoom {zoom}");
            // Along the seam (x = 71 in the canvas), the row through the middle is opaque.
            let seam = ((71.0 - 3.37) * zoom) as u32;
            let row = ((33.0 - 2.71) * zoom) as u32;
            if seam < 160 && row < 90 {
                assert_eq!(shot.pixel(seam, row)[3], 255, "zoom {zoom}: the seam lets what is under it through");
            }
        }
    }
}

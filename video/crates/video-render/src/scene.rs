//! A scene: a canvas made ready for cameras at any frame (`video/DESIGN.md` "The model", phase 4 "fast").
//!
//! The canvas tree is cut into layers, in drawing order. A run of items that never change (rooms) is composed once
//! into one picture with its pyramid; an animation (a monster) keeps one pyramid a frame; a canvas that changes is
//! opened up and its own items cut the same way. A shot then resamples each layer through the camera onto the
//! output, so a frame costs one resampling of the screen plus the animated pieces in view, never a recomposition.
//!
//! Static items are composed together before resampling so that neighbouring rooms join without a seam at a
//! fractional zoom (two half-covered pixels drawn one over the other would not add up to an opaque one). An
//! animation is resampled on its own (its edges are a sprite's edges). The looks (dim, transparency) of the items a
//! layer lies in are applied after resampling. Unlike `Canvas::compose`, a layer inside a smaller canvas is not
//! clipped to that canvas.

use crate::camera::{Camera, Look, Place, Pyramid};
use crate::canvas::{Canvas, Content, Item};
use crate::{Image, RoomPlacement};

enum Picture {
    Still(Pyramid),
    Frames { durations: Vec<u32>, period: u64, pyramids: Vec<Pyramid> },
}

struct Layer {
    picture: Picture,
    place: Place,
    /// Innermost first.
    looks: Vec<Look>,
}

/// A canvas ready to shoot.
pub struct Scene {
    layers: Vec<Layer>,
    pub width: u32,
    pub height: u32,
    /// Every room of the visible renders, where it lands (the canvas's rooms at frame 0).
    pub rooms: Vec<RoomPlacement>,
    /// The frames after which every animation in the scene has looped together (1 when nothing moves).
    pub period: u64,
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

impl Scene {
    /// Cut `canvas` into layers (static runs composed now).
    pub fn new(canvas: &Canvas) -> anyhow::Result<Scene> {
        let mut layers = Vec::new();
        cut(canvas, Place::ORIGIN, &[], &mut layers)?;
        let period = layers.iter().fold(1u64, |p, l| match &l.picture {
            Picture::Frames { period, .. } if *period > 0 => p / gcd(p, *period) * period,
            _ => p,
        });
        Ok(Scene { layers, width: canvas.width, height: canvas.height, rooms: canvas.compose_rooms(), period })
    }

    /// A scene of one picture.
    pub fn of_image(image: Image, rooms: Vec<RoomPlacement>) -> Scene {
        let (width, height) = (image.width, image.height);
        Scene {
            layers: vec![Layer { picture: Picture::Still(Pyramid::new(image)), place: Place::ORIGIN, looks: Vec::new() }],
            width,
            height,
            rooms,
            period: 1,
        }
    }

    /// What `camera` sees at frame `t`.
    pub fn shoot(&self, camera: &Camera, t: u64) -> anyhow::Result<Image> {
        let mut out = Image::new(camera.width, camera.height);
        for layer in &self.layers {
            let pyramid = match &layer.picture {
                Picture::Still(p) => p,
                Picture::Frames { durations, period, pyramids } => {
                    let mut left = t % (*period).max(1);
                    let mut index = pyramids.len() - 1;
                    for (i, d) in durations.iter().enumerate() {
                        if left < u64::from(*d) {
                            index = i;
                            break;
                        }
                        left -= u64::from(*d);
                    }
                    &pyramids[index]
                }
            };
            camera.shoot_onto(pyramid, layer.place, &layer.looks, &mut out)?;
        }
        Ok(out)
    }
}

/// Cut a canvas placed at `place` inside items with `outer` looks (innermost first) into layers.
fn cut(canvas: &Canvas, place: Place, outer: &[Look], layers: &mut Vec<Layer>) -> anyhow::Result<()> {
    let mut order: Vec<&Item> = canvas.items.iter().filter(|i| i.visible).collect();
    order.sort_by_key(|i| i.z);
    let mut run: Vec<Item> = Vec::new();
    let flush = |run: &mut Vec<Item>, layers: &mut Vec<Layer>| -> anyhow::Result<()> {
        if run.is_empty() {
            return Ok(());
        }
        let mut flat = Canvas::new(canvas.width, canvas.height);
        flat.items = std::mem::take(run);
        let image = flat.compose(0)?.image;
        layers.push(Layer { picture: Picture::Still(Pyramid::new(image)), place, looks: outer.to_vec() });
        Ok(())
    };
    for item in order {
        item.check()?;
        if !item.content.is_animated() {
            run.push(item.clone());
            continue;
        }
        flush(&mut run, layers)?;
        let child_place = Place {
            x: place.x + f64::from(item.x) * place.scale,
            y: place.y + f64::from(item.y) * place.scale,
            scale: place.scale * f64::from(item.scale),
        };
        let mut looks: Vec<Look> = look_of(item).into_iter().collect();
        looks.extend_from_slice(outer);
        match &item.content {
            Content::Animation { animation, .. } => {
                let durations: Vec<u32> = animation.frames.iter().map(|f| f.duration).collect();
                let pyramids = animation.frames.iter().map(|f| Pyramid::new(f.render.image.clone())).collect();
                layers.push(Layer {
                    picture: Picture::Frames { durations, period: animation.period(), pyramids },
                    place: child_place,
                    looks,
                });
            }
            Content::Canvas(child) => cut(child, child_place, &looks, layers)?,
            Content::Render { .. } => unreachable!("a render does not change"),
        }
    }
    flush(&mut run, layers)
}

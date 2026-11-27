//! Canvases (`video/DESIGN.md` "The model"): N renders and/or canvases, each placed with x, y, a whole-number scale
//! and z, and each with a dim (fade toward a colour) and a transparency, both in [0, 1]. Composing draws the items
//! lowest z first (equal z in the order added), nearest-neighbour, straight-alpha "over"; what lies outside the
//! canvas is clipped. A canvas holds its children by value (`Arc`), so it can never contain itself.

use crate::{Image, Render, RoomPlacement};
use anyhow::{bail, ensure};
use std::sync::Arc;

/// What an item draws.
#[derive(Clone, Debug)]
pub enum Content {
    /// A render, with the key of its durable artifact (`assets::render_key`).
    Render { key: String, render: Arc<Render> },
    Canvas(Arc<Canvas>),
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
    /// 0 drawn as it is, 1 all `dim_color`.
    pub dim: f32,
    pub dim_color: [u8; 3],
    /// 0 opaque as it is, 1 invisible.
    pub transparency: f32,
}

impl Item {
    /// A content at (x, y), scale 1, z 0, no dim, no transparency.
    pub fn new(name: impl Into<String>, content: Content, x: i32, y: i32) -> Item {
        Item { name: name.into(), content, x, y, scale: 1, z: 0, dim: 0.0, dim_color: [0, 0, 0], transparency: 0.0 }
    }

    /// Refuses a scale below 1 and a dim or transparency outside [0, 1].
    pub fn check(&self) -> anyhow::Result<()> {
        ensure!(self.scale >= 1, "item {}: scale {} is not a whole number of 1 or more", self.name, self.scale);
        ensure!((0.0..=1.0).contains(&self.dim), "item {}: dim {} is not in [0, 1]", self.name, self.dim);
        ensure!(
            (0.0..=1.0).contains(&self.transparency),
            "item {}: transparency {} is not in [0, 1]",
            self.name,
            self.transparency
        );
        Ok(())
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

    pub fn item_mut(&mut self, name: &str) -> anyhow::Result<&mut Item> {
        let names: Vec<String> = self.items.iter().map(|i| i.name.clone()).collect();
        match self.items.iter_mut().find(|i| i.name == name) {
            Some(item) => Ok(item),
            None => bail!("the canvas has no item {name}; it has: {}", names.join(", ")),
        }
    }

    /// Everything but `name` dimmed by `dim` and made `transparency` see-through; `name` drawn as it is.
    pub fn focus(&mut self, name: &str, dim: f32, transparency: f32) -> anyhow::Result<()> {
        self.item_mut(name)?;
        for item in &mut self.items {
            let other = item.name != name;
            item.dim = if other { dim } else { 0.0 };
            item.transparency = if other { transparency } else { 0.0 };
            item.check()?;
        }
        Ok(())
    }

    /// The canvas drawn: its picture and every room of its renders where it lands (rooms of items scaled or placed
    /// partly outside the canvas included as they fall).
    pub fn compose(&self) -> anyhow::Result<Render> {
        let mut out = Render { image: Image::new(self.width, self.height), rooms: Vec::new() };
        let mut order: Vec<&Item> = self.items.iter().collect();
        order.sort_by_key(|i| i.z); // stable: equal z in the order added
        for item in order {
            item.check()?;
            let child = match &item.content {
                Content::Render { render, .. } => render.clone(),
                Content::Canvas(canvas) => Arc::new(canvas.compose()?),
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
fn over(dst: &mut [u8], src: [u8; 4]) {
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
        let image = canvas.compose().unwrap().image;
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
        canvas.focus("b", 0.5, 0.0).unwrap();
        let image = canvas.compose().unwrap().image;
        assert_eq!(image.pixel(0, 0), [50, 50, 50, 255]);
        assert_eq!(image.pixel(1, 0), [100, 100, 100, 255]);
        canvas.focus("b", 0.0, 1.0).unwrap();
        assert_eq!(canvas.compose().unwrap().image.pixel(0, 0), [0, 0, 0, 0]);
        canvas.focus("b", 0.0, 0.5).unwrap();
        assert_eq!(canvas.compose().unwrap().image.pixel(0, 0), [100, 100, 100, 128]);
        assert!(canvas.focus("c", 0.5, 0.0).is_err());
        assert!(canvas.focus("b", 1.5, 0.0).is_err());
    }

    #[test]
    fn half_transparent_over_opaque_mixes() {
        let mut dst = [0u8, 0, 200, 255];
        over(&mut dst, [200, 0, 0, 128]);
        assert_eq!(dst, [100, 0, 100, 255]);
    }
}

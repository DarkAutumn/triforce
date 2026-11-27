//! The video's renders, canvases and their durable artifacts (`video/DESIGN.md` "The model"). A render is a picture
//! in NES pixels, of any shape, transparent wherever it draws nothing: `overworld` (16 x 8 rooms), `dungeons` (the
//! first quest's levels 1-6 and 7-9 as two 16 x 8 grids side by side), `dungeon1`-`dungeon9` (one level's rooms,
//! its bounding box transparent outside them), the two tile sheets; drawn from the ROM by `zelda::graphics`. A
//! canvas ([`canvas`]) places renders and canvases; [`assets`] keeps renders and composed canvases on disk.

pub mod assets;
pub mod camera;
pub mod canvas;

use anyhow::{Context, bail};
use zcore::machine::PALETTE;
use zelda::graphics::{
    self, PatternTable, ROOM_HEIGHT, ROOM_WIDTH, RoomState, background_palette, background_patterns, room_picture,
    room_pixels,
};

/// Straight (not premultiplied) RGBA8, row-major; a new image is all zero: transparent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Image {
    pub fn new(width: u32, height: u32) -> Image {
        Image { width, height, rgba: vec![0; width as usize * height as usize * 4] }
    }

    /// The RGBA of one pixel.
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let i = (y as usize * self.width as usize + x as usize) * 4;
        self.rgba[i..i + 4].try_into().expect("4 bytes")
    }

    /// Draw `width` x `height` NES colour indices at (x, y), opaque.
    fn blit_nes(&mut self, x: u32, y: u32, width: usize, height: usize, pixels: &[u8]) {
        for row in 0..height {
            let start = ((y as usize + row) * self.width as usize + x as usize) * 4;
            let dst = &mut self.rgba[start..start + width * 4];
            for (out, &index) in dst.as_chunks_mut::<4>().0.iter_mut().zip(&pixels[row * width..(row + 1) * width]) {
                let [r, g, b] = PALETTE[usize::from(index & 0x3F)];
                *out = [r, g, b, 255];
            }
        }
    }
}

/// Where a room is in a render (its top-left pixel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoomPlacement {
    pub level: u8,
    pub room: u8,
    pub x: u32,
    pub y: u32,
}

/// A render: its picture and the rooms in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Render {
    pub image: Image,
    pub rooms: Vec<RoomPlacement>,
}

/// A room's size in pixels.
pub const ROOM_W: u32 = ROOM_WIDTH as u32;
pub const ROOM_H: u32 = ROOM_HEIGHT as u32;

/// The renders [`render`] knows.
pub const RENDER_NAMES: [&str; 13] = [
    "overworld",
    "dungeons",
    "dungeon1",
    "dungeon2",
    "dungeon3",
    "dungeon4",
    "dungeon5",
    "dungeon6",
    "dungeon7",
    "dungeon8",
    "dungeon9",
    "tiles-overworld",
    "tiles-dungeon",
];

/// Whether a render draws dark rooms, so that `lit` changes it.
pub fn uses_lit(name: &str) -> bool {
    name == "dungeons" || dungeon_level(name).is_some()
}

/// The level of a `dungeonN` render name.
pub fn dungeon_level(name: &str) -> Option<u8> {
    name.strip_prefix("dungeon").and_then(|n| n.parse().ok()).filter(|n| (1..=9).contains(n))
}

/// A grid of 16 x 8 rooms is this wide and high.
const GRID_W: u32 = 16 * ROOM_W;
const GRID_H: u32 = 8 * ROOM_H;

/// Draw a pristine room (doors closed, secrets unfound) with its top-left pixel at (x, y).
fn draw_room(render: &mut Render, prg: &[u8], patterns: &PatternTable, level: u8, room: u8, at: (u32, u32), lit: bool) {
    let pic = room_picture(prg, level, room, RoomState::default(), lit);
    render.image.blit_nes(at.0, at.1, ROOM_WIDTH, ROOM_HEIGHT, &room_pixels(&pic, patterns)[..]);
    render.rooms.push(RoomPlacement { level, room, x: at.0, y: at.1 });
}

/// A room's place in its 16 x 8 grid.
fn grid_place(room: u8) -> (u32, u32) {
    (u32::from(room % 16) * ROOM_W, u32::from(room / 16) * ROOM_H)
}

/// The overworld's 128 rooms at their map places (4096 x 1408), pristine: secrets unfound.
pub fn overworld(prg: &[u8]) -> Render {
    let mut render = Render { image: Image::new(GRID_W, GRID_H), rooms: Vec::new() };
    let patterns = background_patterns(prg, true);
    for room in 0..128 {
        draw_room(&mut render, prg, &patterns, 0, room, grid_place(room), true);
    }
    render
}

/// Where a dungeon sits in the `dungeons` render: left grid for levels 1-6, right grid for 7-9.
fn dungeons_grid_x(level: u8) -> u32 {
    if level <= 6 { 0 } else { GRID_W }
}

/// The dungeons (8192 x 1408): levels 1-6 in the left 16 x 8 grid, levels 7-9 in the right one, each room of a
/// level at its map place, doors closed; dark rooms lit or unlit. No cellars; a place no level owns is transparent.
pub fn dungeons(prg: &[u8], lit: bool) -> anyhow::Result<Render> {
    let mut render = Render { image: Image::new(2 * GRID_W, GRID_H), rooms: Vec::new() };
    let patterns = background_patterns(prg, false);
    for level in 1..=9 {
        for room in level_rooms(prg, level)? {
            let (x, y) = grid_place(room);
            draw_room(&mut render, prg, &patterns, level, room, (dungeons_grid_x(level) + x, y), lit);
        }
    }
    Ok(render)
}

fn level_rooms(prg: &[u8], level: u8) -> anyhow::Result<Vec<u8>> {
    let rooms = graphics::level_rooms(prg, level).map_err(anyhow::Error::msg)?;
    if rooms.is_empty() {
        bail!("level {level} has no rooms");
    }
    Ok(rooms)
}

/// The top-left room column and row of a level's rooms.
fn dungeon_corner(rooms: &[u8]) -> (u8, u8) {
    (rooms.iter().map(|r| r % 16).min().unwrap_or(0), rooms.iter().map(|r| r / 16).min().unwrap_or(0))
}

/// One dungeon: the bounding box of its rooms, each room at its place relative to the box, transparent where the
/// box has no room of the level.
pub fn dungeon(prg: &[u8], level: u8, lit: bool) -> anyhow::Result<Render> {
    let rooms = level_rooms(prg, level)?;
    let (col0, row0) = dungeon_corner(&rooms);
    let cols = rooms.iter().map(|r| r % 16).max().unwrap_or(0) - col0 + 1;
    let rows = rooms.iter().map(|r| r / 16).max().unwrap_or(0) - row0 + 1;
    let mut render = Render { image: Image::new(u32::from(cols) * ROOM_W, u32::from(rows) * ROOM_H), rooms: Vec::new() };
    let patterns = background_patterns(prg, false);
    for room in rooms {
        let at = (u32::from(room % 16 - col0) * ROOM_W, u32::from(room / 16 - row0) * ROOM_H);
        draw_room(&mut render, prg, &patterns, level, room, at, lit);
    }
    Ok(render)
}

/// Where [`dungeon`]'s top-left pixel goes in the `dungeons` render (and the dungeons canvas).
pub fn dungeon_origin(prg: &[u8], level: u8) -> anyhow::Result<(u32, u32)> {
    let (col0, row0) = dungeon_corner(&level_rooms(prg, level)?);
    Ok((dungeons_grid_x(level) + u32::from(col0) * ROOM_W, u32::from(row0) * ROOM_H))
}

/// The 256 background tiles of the overworld or a dungeon as a 16 x 16 sheet with 1-pixel transparent gutters
/// (271 x 271), in palette row 0 of the overworld or level 1.
pub fn tile_sheet(prg: &[u8], overworld: bool) -> Render {
    let patterns = background_patterns(prg, overworld);
    let colors = background_palette(prg, if overworld { 0 } else { 1 }, true, false)[0];
    let mut image = Image::new(16 * 9 - 1, 16 * 9 - 1);
    for (i, tile) in patterns.0.iter().enumerate() {
        let pixels: Vec<u8> = tile.iter().map(|&v| colors[usize::from(v)]).collect();
        image.blit_nes((i as u32 % 16) * 9, (i as u32 / 16) * 9, 8, 8, &pixels);
    }
    Render { image, rooms: Vec::new() }
}

/// A render by name ([`RENDER_NAMES`]); `lit` matters only where [`uses_lit`].
pub fn render(name: &str, prg: &[u8], lit: bool) -> anyhow::Result<Render> {
    if let Some(level) = dungeon_level(name) {
        return dungeon(prg, level, lit).with_context(|| format!("render {name}"));
    }
    Ok(match name {
        "overworld" => overworld(prg),
        "dungeons" => dungeons(prg, lit)?,
        "tiles-overworld" => tile_sheet(prg, true),
        "tiles-dungeon" => tile_sheet(prg, false),
        _ => bail!("unknown render {name}; known: {}", RENDER_NAMES.join(", ")),
    })
}

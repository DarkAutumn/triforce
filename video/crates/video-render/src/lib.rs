//! The video's renders (`video/DESIGN.md` "The model"): pictures in NES pixels, of any shape, transparent wherever
//! they draw nothing. Phase 1 has the room stills: `overworld` (16 x 8 rooms) and `dungeons` (the first quest's
//! levels 1-6 and 7-9 as two 16 x 8 grids side by side, only the rooms each level owns), drawn from the ROM by
//! `zelda::graphics`, plus the two tile sheets.

use anyhow::bail;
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
            for (out, &index) in dst.chunks_exact_mut(4).zip(&pixels[row * width..(row + 1) * width]) {
                let [r, g, b] = PALETTE[usize::from(index & 0x3F)];
                out.copy_from_slice(&[r, g, b, 255]);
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
#[derive(Clone, Debug)]
pub struct Render {
    pub image: Image,
    pub rooms: Vec<RoomPlacement>,
}

/// A room's size in pixels.
pub const ROOM_W: u32 = ROOM_WIDTH as u32;
pub const ROOM_H: u32 = ROOM_HEIGHT as u32;

/// The renders [`render`] knows.
pub const RENDER_NAMES: [&str; 4] = ["overworld", "dungeons", "tiles-overworld", "tiles-dungeon"];

/// A grid of 16 x 8 rooms is this wide and high.
const GRID_W: u32 = 16 * ROOM_W;
const GRID_H: u32 = 8 * ROOM_H;

fn draw_room(render: &mut Render, prg: &[u8], patterns: &PatternTable, level: u8, room: u8, grid_x: u32, lit: bool) {
    let (x, y) = (grid_x + u32::from(room % 16) * ROOM_W, u32::from(room / 16) * ROOM_H);
    let pic = room_picture(prg, level, room, RoomState::default(), lit);
    render.image.blit_nes(x, y, ROOM_WIDTH, ROOM_HEIGHT, &room_pixels(&pic, patterns)[..]);
    render.rooms.push(RoomPlacement { level, room, x, y });
}

/// The overworld's 128 rooms at their map places (4096 x 1408), pristine: secrets unfound.
pub fn overworld(prg: &[u8]) -> Render {
    let mut render = Render { image: Image::new(GRID_W, GRID_H), rooms: Vec::new() };
    let patterns = background_patterns(prg, true);
    for room in 0..128 {
        draw_room(&mut render, prg, &patterns, 0, room, 0, true);
    }
    render
}

/// The dungeons (8192 x 1408): levels 1-6 in the left 16 x 8 grid, levels 7-9 in the right one, each room of a
/// level at its map place, doors closed; dark rooms lit or unlit. No cellars; a place no level owns is transparent.
pub fn dungeons(prg: &[u8], lit: bool) -> anyhow::Result<Render> {
    let mut render = Render { image: Image::new(2 * GRID_W, GRID_H), rooms: Vec::new() };
    let patterns = background_patterns(prg, false);
    for level in 1..=9 {
        let grid_x = if level <= 6 { 0 } else { GRID_W };
        for room in graphics::level_rooms(prg, level).map_err(anyhow::Error::msg)? {
            draw_room(&mut render, prg, &patterns, level, room, grid_x, lit);
        }
    }
    Ok(render)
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

/// A render by name ([`RENDER_NAMES`]); `lit` matters only for `dungeons`.
pub fn render(name: &str, prg: &[u8], lit: bool) -> anyhow::Result<Render> {
    Ok(match name {
        "overworld" => overworld(prg),
        "dungeons" => dungeons(prg, lit)?,
        "tiles-overworld" => tile_sheet(prg, true),
        "tiles-dungeon" => tile_sheet(prg, false),
        _ => bail!("unknown render {name}; known: {}", RENDER_NAMES.join(", ")),
    })
}

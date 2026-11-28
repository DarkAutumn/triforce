//! A level's background palette and a room drawn into NES colour indices.

use super::chr::PatternTable;
use super::layout::{RoomState, TileMap, play_area_attrs, room_tiles, square_palettes};
use super::levels::{is_dark, level_info};
use super::rom;

/// The fade step of a dark room: series $40 (light room to dark room), step 3 (`Palette_AnimateFade`), 8 bytes
/// for background rows 2 and 3.
const DARK_ROOM_FADE: usize = 0x40 + 3 * 8;

/// A level's background palette, 4 rows of 4 NES colour indices (0-63): rows 0-3 of the level's palette transfer
/// record (`LevelInfo_PalettesTransferBuf`, `3F 00 20` + 32 bytes). A dark room drawn unlit (`dark_room && !lit`)
/// has rows 2-3 at the end of its fade (series $40 step 3 of `LevelInfo_PaletteCycles`); `lit` means nothing for a
/// room that is never dark.
pub fn background_palette(prg: &[u8], level: u8, lit: bool, dark_room: bool) -> [[u8; 4]; 4] {
    let info = level_info(prg, level);
    let record = &info[rom::info::PALETTES..];
    assert_eq!(&record[..3], &[0x3F, 0x00, 0x20], "level {level}'s palette record");
    let mut rows: [[u8; 4]; 4] = std::array::from_fn(|r| record[3 + 4 * r..][..4].try_into().expect("4 colours"));
    if dark_room && !lit {
        let fade = &info[rom::info::PALETTE_CYCLES + DARK_ROOM_FADE..][..8];
        rows[2].copy_from_slice(&fade[..4]);
        rows[3].copy_from_slice(&fade[4..]);
    }
    rows
}

/// A room ready to draw: its tiles, each square's palette row and the palette.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoomPicture {
    pub tiles: TileMap,
    /// Background palette row (0-3) of each 16 x 16 square, `[row][column]`.
    pub palettes: [[u8; 16]; 11],
    /// The background palette, NES colour indices.
    pub colors: [[u8; 4]; 4],
}

/// A room of a level as the game draws it in `state`, lit or (a dark room only) unlit.
pub fn room_picture(prg: &[u8], level: u8, room: u8, state: RoomState, lit: bool) -> RoomPicture {
    RoomPicture {
        tiles: room_tiles(prg, level, room, state),
        palettes: square_palettes(&play_area_attrs(prg, level, room)),
        colors: background_palette(prg, level, lit, is_dark(prg, level, room)),
    }
}

/// Width and height of a room's picture in pixels.
pub const ROOM_WIDTH: usize = 256;
pub const ROOM_HEIGHT: usize = 176;

/// A room's 256 x 176 pixels as NES colour indices, row-major. Pixel value 0 of every palette row is the universal
/// background colour `colors[0][0]` (the PPU's $3F00), so a room is opaque.
pub fn room_pixels(pic: &RoomPicture, patterns: &PatternTable) -> Box<[u8; ROOM_WIDTH * ROOM_HEIGHT]> {
    let mut out = Box::new([0u8; ROOM_WIDTH * ROOM_HEIGHT]);
    let backdrop = pic.colors[0][0];
    for (row, tiles) in pic.tiles.iter().enumerate() {
        for (col, &tile) in tiles.iter().enumerate() {
            let colors = &pic.colors[usize::from(pic.palettes[row / 2][col / 2])];
            let pattern = &patterns.0[usize::from(tile)];
            for py in 0..8 {
                let line = &mut out[(row * 8 + py) * ROOM_WIDTH + col * 8..][..8];
                for (px, dst) in line.iter_mut().enumerate() {
                    let v = pattern[py * 8 + px];
                    *dst = if v == 0 { backdrop } else { colors[usize::from(v)] };
                }
            }
        }
    }
    out
}

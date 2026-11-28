//! Rooms drawn from the ROM, without the emulator: the background pattern tables, each room's tile map, attribute
//! palettes and colours, decoded from the PRG image (`zcore::Rom::prg`) by ports of the game's own layout routines
//! (first quest). `tests/room_graphics.rs` proves them against the running game. Nothing decoded here is stored in
//! the repository: the ROM is not in it. The video (`video/crates/video-render`) keeps what it draws from these as
//! artifacts keyed by its `RENDERER_VERSION`: a change to what is drawn here bumps that.

pub mod chr;
pub mod layout;
pub mod levels;
pub mod monsters;
pub mod palette;
pub mod rom;
pub mod sprites;

pub use chr::{PatternTable, Tile, background_chr, background_patterns, decode_tile};
pub use layout::{RoomState, TileMap, play_area_attrs, room_tiles, room_tiles_by_column, square_palettes};
pub use levels::{Grid, LevelBlock, grid_of, is_dark, level_block, level_info, level_rooms};
pub use palette::{ROOM_HEIGHT, ROOM_WIDTH, RoomPicture, background_palette, room_picture, room_pixels};

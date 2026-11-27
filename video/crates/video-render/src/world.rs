//! The world: one coordinate space, in NES pixels, for everything a camera can travel over. The overworld's 16 x 8
//! rooms at the top (4096 x 1408), the dungeons' two 16 x 8 grids below them (8192 x 1408, levels 1-6 left, 7-9
//! right) after a gap of one room's height. Every room of the game, cellars included, has its place here, so a
//! render that follows the game (a replay overlay) lands on the room it shows.

use crate::{ROOM_H, ROOM_W, dungeons_grid_x};

/// Where the overworld canvas sits in the world.
pub const OVERWORLD: (u32, u32) = (0, 0);
/// Where the dungeons canvas sits in the world: below the overworld, a room's height apart.
pub const DUNGEONS: (u32, u32) = (0, 9 * ROOM_H);
/// The world's size: the dungeons' width, down to the dungeons' last row.
pub const WIDTH: u32 = 32 * ROOM_W;
pub const HEIGHT: u32 = DUNGEONS.1 + 8 * ROOM_H;

/// The world position of a room's top-left pixel (level 0 the overworld, 1-9 the dungeons).
pub fn room_origin(level: u8, room: u8) -> (i32, i32) {
    let (col, row) = (i32::from(room % 16), i32::from(room / 16));
    if level == 0 {
        (OVERWORLD.0 as i32 + col * ROOM_W as i32, OVERWORLD.1 as i32 + row * ROOM_H as i32)
    } else {
        let x = DUNGEONS.0 as i32 + dungeons_grid_x(level) as i32 + col * ROOM_W as i32;
        (x, DUNGEONS.1 as i32 + row * ROOM_H as i32)
    }
}

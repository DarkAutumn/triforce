//! Monster sprites: the sprite pattern table and palette of a level, each object type's draw (ported from the game's
//! draw routines) and its idle animation. (Being written: the types below are the contract.)

/// One OAM record as the game writes it: the sprite's top row on screen is `y + 1`; sprites are 8x16, so `tile`
/// bit 0 picks the pattern table and the top and bottom 8x8 tiles are `tile & $FE` and `tile | 1`; `attr` bits 1-0
/// are the sprite palette row, bit 6 flips horizontally, bit 7 vertically (bit 5, behind the background, is kept as
/// the game writes it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Sprite {
    pub x: u8,
    pub y: u8,
    pub tile: u8,
    pub attr: u8,
}

/// One frame of an animation: its sprites in OAM order (an earlier sprite is drawn over a later one) and how many
/// frames (1/60 s) it shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub duration: u16,
    pub sprites: Vec<Sprite>,
}

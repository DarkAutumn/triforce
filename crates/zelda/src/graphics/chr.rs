//! NES tiles: 8x8 pictures of 2-bit pixels, and the background pattern table the game loads for a level.

use super::rom;

/// One 8x8 tile: 2-bit pixel values (0-3), row-major.
pub type Tile = [u8; 64];

/// Decode an NES 2bpp tile: 16 bytes, plane 0 in bytes 0-7 and plane 1 in bytes 8-15, one byte a row, bit 7 the
/// leftmost pixel.
pub fn decode_tile(bytes16: &[u8]) -> Tile {
    let mut tile = [0u8; 64];
    for row in 0..8 {
        let (lo, hi) = (bytes16[row], bytes16[row + 8]);
        for col in 0..8 {
            let bit = 7 - col;
            tile[row * 8 + col] = (lo >> bit) & 1 | ((hi >> bit) & 1) << 1;
        }
    }
    tile
}

/// A pattern table: 256 tiles.
#[derive(Clone)]
pub struct PatternTable(pub [Tile; 256]);

impl PatternTable {
    /// Decode a 4 KiB pattern table.
    pub fn decode(chr: &[u8; 0x1000]) -> PatternTable {
        PatternTable(std::array::from_fn(|i| decode_tile(&chr[i * 16..i * 16 + 16])))
    }
}

/// The background pattern table ($1000-$1FFF) as the game loads it for the overworld or a dungeon: the common
/// patterns (tiles $00-$6F), the level's (tiles $70-$F1), the common misc patterns (tiles $F2-$FF).
pub fn background_chr(prg: &[u8], overworld: bool) -> Box<[u8; 0x1000]> {
    let level = if overworld { rom::CHR_OW_BG } else { rom::CHR_UW_BG };
    let mut chr = Box::new([0u8; 0x1000]);
    let (common, rest) = chr.split_at_mut(rom::CHR_COMMON_BG_LEN);
    let (level_part, misc) = rest.split_at_mut(rom::CHR_LEVEL_BG_LEN);
    common.copy_from_slice(&prg[rom::CHR_COMMON_BG..][..rom::CHR_COMMON_BG_LEN]);
    level_part.copy_from_slice(&prg[level..][..rom::CHR_LEVEL_BG_LEN]);
    misc.copy_from_slice(&prg[rom::CHR_COMMON_MISC..][..rom::CHR_COMMON_MISC_LEN]);
    chr
}

/// [`background_chr`] decoded into tiles.
pub fn background_patterns(prg: &[u8], overworld: bool) -> PatternTable {
    PatternTable::decode(&background_chr(prg, overworld))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_tile_combines_the_two_planes() {
        let mut bytes = [0u8; 16];
        bytes[0] = 0b1010_0000; // row 0, plane 0: pixels 0 and 2
        bytes[8] = 0b0110_0000; // row 0, plane 1: pixels 1 and 2
        bytes[7] = 0b0000_0001; // row 7, plane 0: pixel 7
        bytes[15] = 0b0000_0001; // row 7, plane 1: pixel 7
        let tile = decode_tile(&bytes);
        assert_eq!(&tile[..4], &[1, 2, 3, 0]);
        assert_eq!(tile[63], 3);
        assert_eq!(tile.iter().filter(|&&p| p != 0).count(), 4);
    }
}

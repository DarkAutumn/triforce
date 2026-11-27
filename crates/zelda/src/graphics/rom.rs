//! Where the room graphics live in the PRG image (the 128 KiB after the iNES header, `zcore::Rom::prg`), first
//! quest. Every offset is a PRG offset; the label in `zelda-asm/` is named beside it. The blob offsets are
//! `zelda-asm/data/README.md`'s; the `.BYTE` tables were located by `romdata.Source.rom_find` on their source bytes.

/// `Chr_CommonBackgroundPatterns`: background pattern table $1000-$16FF (tiles $00-$6F), every level.
pub const CHR_COMMON_BG: usize = 0x0877F;
/// `Chr_CommonMiscPatterns`: background pattern table $1F20-$1FFF (tiles $F2-$FF), every level.
pub const CHR_COMMON_MISC: usize = 0x08E7F;
/// `Chr_PatternsUWBackground`: background pattern table $1700-$1F1F (tiles $70-$F1) in a dungeon.
pub const CHR_UW_BG: usize = 0x0C11B;
/// `Chr_PatternsOWBackground`: background pattern table $1700-$1F1F (tiles $70-$F1) on the overworld.
pub const CHR_OW_BG: usize = 0x0C93B;
/// Lengths of the three pattern blocks above.
pub const CHR_COMMON_BG_LEN: usize = 0x700;
pub const CHR_LEVEL_BG_LEN: usize = 0x820;
pub const CHR_COMMON_MISC_LEN: usize = 0xE0;

/// `RoomLayout_RoomsOW`: 16-byte overworld room layouts, one byte per square column.
pub const ROOM_LAYOUTS_OW: usize = 0x15418;
/// `RoomLayout_RoomsUW`: 12-byte dungeon floor layouts, one byte per square column.
pub const ROOM_LAYOUTS_UW: usize = 0x160DE;

/// `Level_BlockOW`: the overworld's level block, six 128-byte arrays A-F.
pub const LEVEL_BLOCK_OW: usize = 0x18400;
/// `Level_BlockUW1to6Q1`: the level block of levels 1-6.
pub const LEVEL_BLOCK_UW_1TO6: usize = 0x18700;
/// `Level_BlockUW7to9Q1`: the level block of levels 7-9.
pub const LEVEL_BLOCK_UW_7TO9: usize = 0x18A00;
/// `Level_InfoOW`: the overworld's level info; level N's (`Level_InfoUW<N>`) follows at `+ N * LEVEL_INFO_LEN`.
pub const LEVEL_INFO_OW: usize = 0x19300;
/// Size of one level info block.
pub const LEVEL_INFO_LEN: usize = 0xFC;

/// Field offsets inside a level info block (`zelda-asm/src/Variables.inc`, base `LevelInfo_PalettesTransferBuf`
/// $6B7E).
pub mod info {
    /// `LevelInfo_PalettesTransferBuf`: PPU record `3F 00 20` + 32 palette bytes; background rows 0-3 at +3.
    pub const PALETTES: usize = 0x00;
    /// `LevelInfo_ShortcutOrItemPosArray`: 4 positions, high nibble X, low nibble Y (each * $10).
    pub const SHORTCUT_OR_ITEM_POS: usize = 0x29;
    /// `LevelInfo_SubmenuMapRotation`.
    pub const SUBMENU_MAP_ROTATION: usize = 0x2D;
    /// `LevelInfo_StartRoomId`.
    pub const START_ROOM: usize = 0x2F;
    /// `LevelInfo_CellarRoomIdArray`: 10 room ids, $FF-padded.
    pub const CELLARS: usize = 0x34;
    /// `LevelInfo_SubmenuMapMask`: 16 bytes, per map column bit 7 - r set = a room in row r.
    pub const SUBMENU_MAP_MASK: usize = 0x3F;
    /// `LevelInfo_PaletteCycles`: fade series of 4 steps of 8 bytes (background rows 2-3).
    pub const PALETTE_CYCLES: usize = 0x7C;
}

/// `RoomLayout_OWSquareTiles` (56 bytes): an overworld square's first tile, by square index.
pub const OW_SQUARE_TILES: usize = 0x1697C;
/// `RoomLayout_OWSecondarySquareTiles` (64 bytes): the four tiles of squares $00-$0F.
pub const OW_SECONDARY_SQUARE_TILES: usize = 0x169B4;
/// `RoomLayout_TileObjSquareTilesOW` (6 bytes): the tile drawn for placeholder squares $E5-$EA.
pub const OW_TILE_OBJ_SQUARE_TILES: usize = 0x16976;
/// `RoomLayout_TileObjTypes` (6 bytes): the tile object type of placeholder squares $E5-$EA.
pub const OW_TILE_OBJ_TYPES: usize = 0x16970;
/// `ColumnDirectoryOW` (bank 6; copied to RAM as `RoomLayout_ColumnDirectoryOW`): 16 CPU addresses of the overworld
/// column heaps in bank 5. Entry 0 is patched in RAM to `RoomLayout_ColumnHeapOW0` in the overworld, which it
/// already is.
pub const OW_COLUMN_DIRECTORY: usize = 0x19D0F;

/// `RoomLayout_UWWallTiles` (78 bytes): the wall outline of the left half of every dungeon room.
pub const UW_WALL_TILES: usize = 0x15FA0;
/// `Door_FaceTilesE`, `Door_FaceTilesW`, `Door_FaceTilesS`, `Door_FaceTilesN` (5 faces x 12 tiles each), by
/// direction index (0 E, 1 W, 2 S, 3 N).
pub const DOOR_FACE_TILES: [usize; 4] = [0x15FEE, 0x1602A, 0x16066, 0x160A2];
/// `RoomLayout_UWSquareTiles` (8 bytes): a dungeon floor square's tile, by square index.
pub const UW_SQUARE_TILES: usize = 0x16718;
/// `RoomLayout_UWColumnHeapAddrs`: 10 CPU addresses of the dungeon column heaps in bank 5.
pub const UW_COLUMN_HEAP_ADDRS: usize = 0x16704;
/// `Room_PaletteSelectorAttrs` (4 bytes): an attribute byte using one palette in all four quadrants.
pub const PALETTE_SELECTOR_ATTRS: usize = 0x143D3;

/// The bank the room layout code and its data run from (`$8000-$BFFF`).
const LAYOUT_BANK: usize = 5;

/// PRG offset of a bank-5 CPU address ($8000-$BFFF).
pub fn bank5_offset(cpu: u16) -> usize {
    debug_assert!((0x8000..0xC000).contains(&cpu), "${cpu:04X} is outside the switchable bank");
    LAYOUT_BANK * 0x4000 + usize::from(cpu - 0x8000)
}

/// The little-endian CPU address at a PRG offset.
pub fn read_addr(prg: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([prg[offset], prg[offset + 1]])
}

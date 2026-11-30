//! A room's play area tile map (32 x 22 tiles), laid out exactly as the game writes `PlayAreaTiles` ($6530):
//! `RoomLayout_LayOutRoom` and what it calls, ported routine by routine.

use super::levels::{LevelBlock, grid_of, level_block, level_info};
use super::rom;

/// A room's tile map, `[row][column]`: 22 rows of 32 tiles (the play area under the status bar).
pub type TileMap = [[u8; 32]; 22];

/// Tiles in one column of the game's tile map (it is stored by column).
const COLUMN: usize = 22;

/// The room's saved and current state that changes how it is laid out. `Default` is the pristine room: no secret
/// found, no door opened.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoomState {
    /// The room's flag byte (`RoomFlags_Get`, the level's 128 bytes in `WorldFlags`). Overworld: bit 7 = its secret
    /// was found (a tree or rock wall placeholder becomes stairs or a cave mouth), bit 5 = its shortcut stairs are
    /// shown. Dungeon: bits 0-3 = doors opened on an earlier visit, as direction bits (1 E, 2 W, 4 S, 8 N); they are
    /// ORed into `opened_doors` (`Door_AddRoomFlagsToOpenedDoors`).
    pub room_flags: u8,
    /// `CurOpenedDoors` ($EE) when the room is laid out, dungeons only: direction bits (1 E, 2 W, 4 S, 8 N) of the
    /// doors drawn open (a key door, a bombed wall, a shutter). The scroll code sets the side Link enters by.
    pub opened_doors: u8,
}

/// The tile map of a room of a level (0 the overworld, 1-9 the dungeons), first quest.
pub fn room_tiles(prg: &[u8], level: u8, room: u8, state: RoomState) -> TileMap {
    let map = room_tiles_by_column(prg, level, room, state);
    std::array::from_fn(|row| std::array::from_fn(|col| map[col * COLUMN + row]))
}

/// [`room_tiles`] in the game's own order: by column, 22 tiles a column (tile (col, row) at `col * 22 + row`).
pub fn room_tiles_by_column(prg: &[u8], level: u8, room: u8, state: RoomState) -> [u8; 704] {
    assert!(room < 0x80, "room 0x{room:02x} is not 0-$7F");
    let block = level_block(prg, grid_of(level));
    let mut map = [0u8; 704];
    if level == 0 {
        let tile_obj = lay_out_ow(prg, &block, room, state.room_flags, &mut map);
        restore_stairs_ow(prg, &block, room, state.room_flags, tile_obj, &mut map);
    } else {
        map.fill(0xF6);
        fill_walls(prg, &mut map);
        lay_out_doors(prg, &block, room, state.opened_doors | state.room_flags & 0x0F, &mut map);
        lay_out_uw_floor(prg, &block, room, &mut map);
    }
    map
}

/// The overworld room's tile object, the type `Room_SetUpTileObjOW` puts in object slot $0B when the room is entered
/// fresh: the dock ($61) in rooms $3F and $55, else the layout's placeholder (`RoomTileObjType`, 0 for none).
pub fn ow_tile_object(prg: &[u8], room: u8) -> u8 {
    if room == 0x3F || room == 0x55 {
        return 0x61;
    }
    let mut scratch = [0u8; 704];
    lay_out_ow(prg, &level_block(prg, grid_of(0)), room, 0, &mut scratch)
}

/// `RoomLayout_LayOutRoomOW` and `RoomLayout_LayOutRoomOrCaveOW`: 16 columns of 11 squares from the room's layout.
/// Returns the room's tile object type (`RoomTileObjType`; 0 when no placeholder was laid out).
fn lay_out_ow(prg: &[u8], block: &LevelBlock, room: u8, flags: u8, map: &mut [u8; 704]) -> u8 {
    let layout_id = usize::from(block.d[usize::from(room)] & 0x7F);
    let layout = &prg[rom::ROOM_LAYOUTS_OW + 16 * layout_id..][..16];
    let squares = &prg[rom::OW_SQUARE_TILES..][..0x38];
    let obj_tiles = &prg[rom::OW_TILE_OBJ_SQUARE_TILES..][..6];
    let secret = flags & 0x80 != 0;
    let mut tile_obj = 0u8;
    let mut cursor = 0usize;
    let mut pending = 0u8; // [0C]: $40 while a doubled square has been written once (kept across columns)
    for &column in layout {
        let heap = rom::bank5_offset(rom::read_addr(prg, rom::OW_COLUMN_DIRECTORY + 2 * usize::from(column >> 4)));
        let mut p = heap + column_start(prg, heap, column & 0x0F);
        for _ in 0..11 {
            let desc = prg[p];
            let mut index = desc & 0x3F;
            let mut tile = squares[usize::from(index)];
            if secret {
                match tile {
                    0xE7 | 0xEA => (index, tile) = (0x10, 0x70), // tree: stairs
                    0xE6 => (index, tile) = (0x0C, 0x0C),        // rock wall: cave mouth
                    _ => {}
                }
            }
            if (0xE5..=0xEA).contains(&tile) {
                // RoomLayout_CheckTileObj: the placeholder is the room's tile object, drawn as its real tile.
                tile_obj = prg[rom::OW_TILE_OBJ_TYPES + usize::from(tile - 0xE5)];
                tile = obj_tiles[usize::from(tile - 0xE5)];
            }
            write_square_ow(prg, map, cursor, index, tile);
            cursor += 2;
            if desc & 0x40 != 0 {
                pending ^= 0x40;
                if pending != 0 {
                    continue;
                }
            }
            p += 1;
        }
        cursor += COLUMN;
    }
    tile_obj
}

/// Index of the `n`-th column start (a descriptor with bit 7 set, counting from 0) in a column heap.
fn column_start(prg: &[u8], heap: usize, n: u8) -> usize {
    let mut left = i32::from(n);
    let mut y = 0usize;
    loop {
        if prg[heap + y] & 0x80 != 0 {
            left -= 1;
            if left < 0 {
                return y;
            }
        }
        y += 1;
    }
}

/// `RoomLayout_WriteSquareOW`: square index $10 and up writes tiles T..T+3 (top-left, bottom-left, top-right,
/// bottom-right); below $10 the four tiles of `RoomLayout_OWSecondarySquareTiles`.
fn write_square_ow(prg: &[u8], map: &mut [u8; 704], at: usize, index: u8, tile: u8) {
    let cells = if index >= 0x10 {
        [tile, tile.wrapping_add(1), tile.wrapping_add(2), tile.wrapping_add(3)]
    } else {
        prg[rom::OW_SECONDARY_SQUARE_TILES + 4 * usize::from(index)..][..4].try_into().expect("4 tiles")
    };
    map[at] = cells[0];
    map[at + 1] = cells[1];
    map[at + COLUMN] = cells[2];
    map[at + COLUMN + 1] = cells[3];
}

/// `Secret_RestoreStairsOW`: a room whose secret is not found but whose flag bit 5 is set shows its shortcut stairs
/// at its stairs spot (not over a gravestone).
fn restore_stairs_ow(prg: &[u8], block: &LevelBlock, room: u8, flags: u8, tile_obj: u8, map: &mut [u8; 704]) {
    if flags & 0x80 != 0 || flags & 0x20 == 0 {
        return;
    }
    let info = level_info(prg, 0);
    let pos = info[rom::info::SHORTCUT_OR_ITEM_POS + usize::from((block.f[usize::from(room)] & 0x30) >> 4)];
    let (x, y) = (pos & 0xF0, (pos & 0x0F) << 4);
    let at = usize::from(x >> 3) * COLUMN + usize::from(y.wrapping_sub(0x40) >> 3);
    let (index, tile) = match map[at] {
        0xBC => return,
        0xD8 if tile_obj != 0x62 => (0x0C, 0x0C),
        _ => (0x10, 0x70),
    };
    write_square_ow(prg, map, at, index, tile);
}

/// `RoomLayout_FillWalls`: the wall outline of every dungeon room. Pass 1 writes `RoomLayout_UWWallTiles` into
/// columns 1-15 (top half down from row 1, its flipped copy up from row 20); pass 2 copies the left half into the
/// right half rotated by 180 degrees.
fn fill_walls(prg: &[u8], map: &mut [u8; 704]) {
    let walls = &prg[rom::UW_WALL_TILES..][..0x4E];
    let (mut top, mut bottom) = (0x17usize, 0x2Ausize);
    let mut left = 10u8; // [06]
    for &tile in walls {
        let (top_step, bottom_step) = if tile == 0 {
            left = 0x13;
            (0x13, 0x19)
        } else {
            map[top] = tile;
            map[bottom] = if tile == 0xDE || tile >= 0xE2 { tile } else { tile + 1 };
            left -= 1;
            if left == 0 {
                left = 10;
                (0x0D, 0x1F)
            } else {
                (1, 1)
            }
        };
        top += top_step;
        if bottom_step == 1 {
            bottom -= 1;
        } else {
            bottom += bottom_step;
        }
    }
    for i in 0..0x160 {
        let tile = map[i];
        map[703 - i] = match tile {
            0xDD => 0xDC,
            0xE0.. => tile,
            0xDC.. => tile + 1,
            _ => tile + 2,
        };
    }
}

/// `Door_LayOut`: a face on each side whose door type is not a wall (1-3), open or closed by `opened`
/// (direction bits 1 E, 2 W, 4 S, 8 N).
fn lay_out_doors(prg: &[u8], block: &LevelBlock, room: u8, opened: u8, map: &mut [u8; 704]) {
    let r = usize::from(room);
    for dir in 0..4 {
        let kind = door_type(block.a[r], block.b[r], dir);
        let open = opened & (1 << dir) != 0;
        let face = match (kind, open) {
            (1..=3, _) => continue,
            (0, _) | (5..=7, true) => 1,
            (5 | 6, false) => 2,
            (7, false) => 3,
            (4, false) => 4,
            (4, true) => 5,
            _ => unreachable!("door type {kind}"),
        };
        for ((col, row), tile) in door_face(prg, dir, face) {
            map[col * COLUMN + row] = tile;
        }
    }
}

/// The tiles of a dungeon door's face on side `dir` (direction index 0 E, 1 W, 2 S, 3 N): `face` 1 open doorway, 2
/// locked door, 3 shutter, 4 bombable wall (plain-wall tiles), 5 bombed hole (`Door_PlayAreaAddrsLo/Hi`,
/// `DoorFaceTiles`): each tile's (column, row) in the play area's tile map and the tile.
pub fn door_face(prg: &[u8], dir: usize, face: usize) -> [((usize, usize), u8); 12] {
    // Top-left tile of each door, by direction index: `Door_PlayAreaAddrsLo/Hi`.
    const PLACE: [(usize, usize); 4] = [(28, 9), (1, 9), (14, 18), (14, 1)];
    assert!(dir < 4 && (1..=5).contains(&face), "door side {dir}, face {face}");
    let tiles = &prg[rom::DOOR_FACE_TILES[dir] + 12 * (face - 1)..][..12];
    let (col, row) = PLACE[dir];
    std::array::from_fn(|k| {
        let (half, j) = (k / 6, k % 6);
        // Each half is stored by column: E and W 3 columns of 2 rows, S and N 2 columns of 3 rows.
        let (c, rr) = if dir < 2 { (j / 2, half * 2 + j % 2) } else { (half * 2 + j / 3, j % 3) };
        ((col + c, row + rr), tiles[k])
    })
}

/// `Door_FindTypeByDirBit`: the door type (0 open, 1 wall, 2-3 false wall, 4 bombable, 5-6 key, 7 shutter) of a
/// side, by direction index (0 E, 1 W, 2 S, 3 N): attribute A bits 7-5 N, 4-2 S; B bits 7-5 W, 4-2 E.
pub fn door_type(attr_a: u8, attr_b: u8, dir: usize) -> u8 {
    match dir {
        0 => (attr_b >> 2) & 7,
        1 => attr_b >> 5,
        2 => (attr_a >> 2) & 7,
        3 => attr_a >> 5,
        _ => panic!("direction index {dir} is not 0-3"),
    }
}

/// `RoomLayout_LayOutUWFloor`: 12 columns of 7 squares from tile column 4, row 4.
fn lay_out_uw_floor(prg: &[u8], block: &LevelBlock, room: u8, map: &mut [u8; 704]) {
    let layout_id = usize::from(block.d[usize::from(room)] & 0x3F);
    let layout = &prg[rom::ROOM_LAYOUTS_UW + 12 * layout_id..][..12];
    let squares = &prg[rom::UW_SQUARE_TILES..][..8];
    let mut cursor = 4 * COLUMN + 4;
    for &column in layout {
        let heap_index = usize::from(column >> 4);
        assert!(heap_index < 10, "floor layout 0x{layout_id:02x} names column heap {heap_index}");
        let heap = rom::bank5_offset(rom::read_addr(prg, rom::UW_COLUMN_HEAP_ADDRS + 2 * heap_index));
        let mut p = heap + column_start(prg, heap, column & 0x0F);
        let mut repeats = 0u8; // [08]
        for _ in 0..7 {
            let desc = prg[p];
            write_square_uw(map, cursor, squares[usize::from(desc & 0x07)]);
            cursor += 2;
            if (desc & 0x70) >> 4 == repeats {
                repeats = 0;
                p += 1;
            } else {
                repeats += 1;
            }
        }
        cursor += 0x1E;
    }
}

/// `RoomLayout_WriteSquareUW`: tiles $70-$F2 are the first of four consecutive tiles; any other fills all four.
fn write_square_uw(map: &mut [u8; 704], at: usize, tile: u8) {
    let cells = if (0x70..0xF3).contains(&tile) { [tile, tile + 1, tile + 2, tile + 3] } else { [tile; 4] };
    map[at] = cells[0];
    map[at + 1] = cells[1];
    map[at + COLUMN] = cells[2];
    map[at + COLUMN + 1] = cells[3];
}

/// `Room_FillPlayAreaAttrs`: the 48 attribute bytes of the play area (`PlayAreaAttrs`, sent to $23D0-$23FF). The
/// outer palette (`LevelBlockAttrsA` bits 1-0) everywhere; the inner (`LevelBlockAttrsB` bits 1-0) in attribute
/// columns 1-6 of rows 1-3 and the top half of row 4.
pub fn play_area_attrs(prg: &[u8], level: u8, room: u8) -> [u8; 48] {
    let block = level_block(prg, grid_of(level));
    let r = usize::from(room);
    let selector = &prg[rom::PALETTE_SELECTOR_ATTRS..][..4];
    let mut attrs = [selector[usize::from(block.a[r] & 3)]; 48];
    let inner = selector[usize::from(block.b[r] & 3)];
    for (y, attr) in attrs.iter_mut().enumerate().take(0x27).skip(9) {
        if matches!(y & 7, 0 | 7) {
            continue;
        }
        *attr = if y >= 0x21 { *attr & 0xF0 | inner & 0x0F } else { inner };
    }
    attrs
}

/// The background palette row (0-3) of each 16 x 16 square of the play area, `[row][column]`, from its attribute
/// bytes: square (sr, sc) is byte `(sr / 2) * 8 + sc / 2`, bits `(sr % 2) * 4 + (sc % 2) * 2` (the play area starts
/// at screen y 64, attribute row 2: $23D0).
pub fn square_palettes(attrs: &[u8; 48]) -> [[u8; 16]; 11] {
    std::array::from_fn(|sr| {
        std::array::from_fn(|sc| attrs[(sr / 2) * 8 + sc / 2] >> ((sr % 2) * 4 + (sc % 2) * 2) & 3)
    })
}

//! First-quest levels as the ROM holds them: level blocks, level info, which rooms belong to a level.

use super::rom;

/// The three first-quest level blocks: the overworld, levels 1-6, levels 7-9.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grid {
    Overworld,
    Uw1to6,
    Uw7to9,
}

/// A level block: six arrays of 128 room attributes (`LevelBlockAttrsA`-`F`).
#[derive(Clone, Debug)]
pub struct LevelBlock {
    pub a: [u8; 128],
    pub b: [u8; 128],
    pub c: [u8; 128],
    pub d: [u8; 128],
    pub e: [u8; 128],
    pub f: [u8; 128],
}

/// The block a level's rooms are in.
pub fn grid_of(level: u8) -> Grid {
    match level {
        0 => Grid::Overworld,
        1..=6 => Grid::Uw1to6,
        7..=9 => Grid::Uw7to9,
        _ => panic!("level {level} is not 0-9"),
    }
}

/// The levels whose rooms are in a block, in level order.
pub fn levels_of(grid: Grid) -> std::ops::RangeInclusive<u8> {
    match grid {
        Grid::Overworld => 0..=0,
        Grid::Uw1to6 => 1..=6,
        Grid::Uw7to9 => 7..=9,
    }
}

/// A level block read from the ROM.
pub fn level_block(prg: &[u8], grid: Grid) -> LevelBlock {
    let base = match grid {
        Grid::Overworld => rom::LEVEL_BLOCK_OW,
        Grid::Uw1to6 => rom::LEVEL_BLOCK_UW_1TO6,
        Grid::Uw7to9 => rom::LEVEL_BLOCK_UW_7TO9,
    };
    let array = |i: usize| -> [u8; 128] { prg[base + i * 128..][..128].try_into().expect("128 bytes") };
    LevelBlock { a: array(0), b: array(1), c: array(2), d: array(3), e: array(4), f: array(5) }
}

/// A level's info block (252 bytes): level 0 is the overworld, 1-9 the dungeons.
pub fn level_info(prg: &[u8], level: u8) -> &[u8] {
    assert!(level <= 9, "level {level} is not 0-9");
    &prg[rom::LEVEL_INFO_OW + usize::from(level) * rom::LEVEL_INFO_LEN..][..rom::LEVEL_INFO_LEN]
}

/// The X of the ladder in cellar `cellar` of `level` that leads to room `to` (asm:Mode9Cellar_LinkStartXs: $30 the
/// left, $C0 the right): Link leaves a cellar walking up past Y $40, to the room in `LevelBlockAttrsA` when his X is
/// below $80, else `LevelBlockAttrsB` (asm:Warp_CheckSubroomExit). An item cellar's halves lead to the same room: its
/// one ladder, the left. None when neither does (or `to` is unknown and the halves differ).
pub fn cellar_ladder_x(prg: &[u8], level: u8, cellar: u8, to: Option<u8>) -> Option<u8> {
    let block = level_block(prg, grid_of(level));
    let (left, right) = (block.a[usize::from(cellar & 0x7F)], block.b[usize::from(cellar & 0x7F)]);
    match to {
        Some(room) if room == left => Some(0x30),
        Some(room) if room == right => Some(0xC0),
        None if left == right => Some(0x30),
        _ => None,
    }
}

/// Whether a room is dark until lit (`Room_IsDark_Bank5`: `LevelBlockAttrsE` bit 7; never on the overworld).
pub fn is_dark(prg: &[u8], level: u8, room: u8) -> bool {
    level != 0 && level_block(prg, grid_of(level)).e[usize::from(room)] & 0x80 != 0
}

/// The rooms a level's submenu map shows: map column c of the mask, after the rotation, has bit 7 - r set for a
/// room in row r (`romdata.Game.members`).
fn map_rooms(info: &[u8]) -> Vec<u8> {
    let rot = usize::from(info[rom::info::SUBMENU_MAP_ROTATION]);
    let mask = &info[rom::info::SUBMENU_MAP_MASK..][..16];
    (0..8u8)
        .flat_map(|r| (0..16u8).map(move |c| (r, c)))
        .filter(|&(r, c)| mask[(usize::from(c) + rot) & 15] & (0x80 >> r) != 0)
        .map(|(r, c)| r * 16 + c)
        .collect()
}

/// The rooms of a level, sorted (`romdata.Level`): the rooms its submenu map shows (the levels of a block claim
/// theirs in level order), plus the rooms of the block that no map shows, that are no cellar, and that a door joins
/// to a room of the level (a side counts as a door unless both rooms have a wall there). The overworld is all 128
/// rooms. Err if a loose room has doors into two levels.
pub fn level_rooms(prg: &[u8], level: u8) -> Result<Vec<u8>, String> {
    let grid = grid_of(level);
    if grid == Grid::Overworld {
        return Ok((0..128).collect());
    }
    let block = level_block(prg, grid);
    let mut owner: [Option<u8>; 128] = [None; 128];
    let mut cellar_listed = [false; 128];
    for other in levels_of(grid) {
        let info = level_info(prg, other);
        for room in map_rooms(info) {
            owner[usize::from(room)].get_or_insert(other);
        }
        for &c in &info[rom::info::CELLARS..][..10] {
            if c < 0x80 {
                cellar_listed[usize::from(c)] = true;
            }
        }
    }
    // Door types by side, in the order N, S, W, E (the opposite side of side i is i ^ 1).
    let doors = |r: usize| [block.a[r] >> 5, (block.a[r] >> 2) & 7, block.b[r] >> 5, (block.b[r] >> 2) & 7];
    const SIDES: [i32; 4] = [-16, 16, -1, 1];
    let loose: Vec<usize> = (0..128)
        .filter(|&r| owner[r].is_none() && !cellar_listed[r] && block.d[r] & 0x3F < 0x3E)
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for &r in &loose {
            if owner[r].is_some() {
                continue;
            }
            let mut near: Vec<u8> = Vec::new();
            for (i, delta) in SIDES.iter().enumerate() {
                let n = r as i32 + delta;
                if !(0..128).contains(&n) || (delta.abs() == 1 && n / 16 != r as i32 / 16) {
                    continue;
                }
                let n = n as usize;
                if let Some(o) = owner[n]
                    && (doors(r)[i] != 1 || doors(n)[i ^ 1] != 1)
                    && !near.contains(&o)
                {
                    near.push(o);
                }
            }
            if near.len() > 1 {
                near.sort_unstable();
                return Err(format!("room 0x{r:02x} is on no map and has doors to levels {near:?}"));
            }
            if let Some(&o) = near.first() {
                owner[r] = Some(o);
                changed = true;
            }
        }
    }
    Ok((0..128u8).filter(|&r| owner[usize::from(r)] == Some(level)).collect())
}

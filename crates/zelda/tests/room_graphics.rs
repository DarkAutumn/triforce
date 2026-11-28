//! `zelda::graphics` against the running game: for every named state that reaches a room in play (game mode 5), the
//! tile map, attribute bytes, background palette and background patterns decoded from the ROM equal what the game
//! put in RAM and the PPU, and the decoded pixels equal the screen wherever no sprite is drawn.
#![cfg(feature = "zcore")]

mod common;

use common::{is_cellar, named_states, rom};
use std::collections::BTreeMap;
use zcore::ZCore;
use zelda::Nes;
use zelda::graphics::{
    RoomState, background_chr, background_patterns, background_palette, is_dark, level_rooms, play_area_attrs,
    room_picture, room_pixels, room_tiles_by_column,
};
use zelda::room_entry::room_flags_base;

/// A room in play: the core at its first frame of game mode 5, with what the layout read.
struct InPlay {
    core: ZCore,
    level: u8,
    room: u8,
    state: RoomState,
}

/// The named state at its first frame of mode 5 ([`common::to_play`]) and the room it shows.
fn to_play(name: &str, render: bool) -> Option<InPlay> {
    let core = common::to_play(name, render)?;
    let (level, room) = (core.ram()[0x10], core.ram()[0xEB]);
    let room_flags = core.peek(room_flags_base(&core, level) + u16::from(room));
    let state = RoomState { room_flags, opened_doors: if level == 0 { 0 } else { core.ram()[0xEE] } };
    Some(InPlay { core, level, room, state })
}

fn first_difference(a: &[u8], b: &[u8]) -> String {
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(i) => format!("first at (col {}, row {}): decoded {:02X}, game {:02X}", i / 22, i % 22, a[i], b[i]),
        None => "lengths differ".into(),
    }
}

#[test]
fn rooms_match_the_game() {
    let Some(rom) = rom() else { return };
    let prg = rom.prg();
    let chr = [background_chr(prg, true), background_chr(prg, false)];
    let mut per_level: BTreeMap<u8, usize> = BTreeMap::new();
    let (mut dark_lit, mut dark_unlit) = (0, 0);
    let mut failures = Vec::new();
    for name in named_states() {
        let Some(play) = to_play(&name, false) else { continue };
        let InPlay { core, level, room, state } = &play;
        let (level, room) = (*level, *room);
        if is_cellar(prg, level, room) {
            continue;
        }
        let at = format!("{name}: level {level} room 0x{room:02x} {state:?}");
        *per_level.entry(level).or_default() += 1;

        let tiles = room_tiles_by_column(prg, level, room, *state);
        let game_tiles = &core.prg_ram()[0x530..0x530 + 704];
        if tiles[..] != game_tiles[..] {
            failures.push(format!("{at}: tiles differ, {}", first_difference(&tiles, game_tiles)));
        }
        let attrs = play_area_attrs(prg, level, room);
        if attrs[..] != core.ram()[0x530..0x560] {
            failures.push(format!("{at}: attributes {attrs:02X?} != game {:02X?}", &core.ram()[0x530..0x560]));
        }
        let ppu: Vec<u8> = (0..16).map(|i| core.bus().ppu_bus_peek(0x3F00 + i)).collect();
        let dark = is_dark(prg, level, room);
        let lit: Vec<u8> = background_palette(prg, level, true, dark).concat();
        let unlit: Vec<u8> = background_palette(prg, level, false, dark).concat();
        if ppu[..8] != lit[..8] {
            failures.push(format!("{at}: palette rows 0-1 {:02X?} != game {:02X?}", &lit[..8], &ppu[..8]));
        } else if ppu[8..] == lit[8..] {
            dark_lit += usize::from(dark);
        } else if dark && ppu[8..] == unlit[8..] {
            dark_unlit += 1;
        } else {
            failures.push(format!("{at}: palette rows 2-3 {:02X?} (unlit {:02X?}) != game {:02X?}", &lit[8..], &unlit[8..], &ppu[8..]));
        }
        let game_chr: Vec<u8> = (0..0x1000).map(|i| core.bus().ppu_bus_peek(0x1000 + i)).collect();
        if chr[usize::from(level > 0)][..] != game_chr[..] {
            let i = game_chr.iter().zip(chr[usize::from(level > 0)].iter()).position(|(a, b)| a != b).unwrap();
            failures.push(format!("{at}: background CHR differs first at ${:04X}", 0x1000 + i));
        }
    }
    eprintln!("rooms checked per level: {per_level:?}; dark rooms lit {dark_lit}, unlit {dark_unlit}");
    assert!(failures.is_empty(), "{} mismatches:\n{}", failures.len(), failures.join("\n"));
    for level in 0..=9 {
        assert!(per_level.contains_key(&level), "no state reaches a room of level {level}");
    }
    assert!(dark_unlit > 0, "no dark room was seen unlit");
}

#[test]
fn room_pixels_match_the_screen() {
    let Some(rom) = rom() else { return };
    let prg = rom.prg();
    let patterns = [background_patterns(prg, true), background_patterns(prg, false)];
    // Four rooms of every level: the states whose names start with the level ("3_7cs_0").
    let mut checked = [0usize; 10];
    let mut failures = Vec::new();
    for name in named_states() {
        let Some(level) = name.split('_').next().and_then(|l| l.parse::<usize>().ok()).filter(|&l| l <= 9) else {
            continue;
        };
        if checked[level] == 4 {
            continue;
        }
        let Some(mut play) = to_play(&name, true) else { continue };
        if usize::from(play.level) != level || is_cellar(prg, play.level, play.room) {
            continue;
        }
        // The frame drawn next shows this frame's tile map; mask the sprites of OAM before and after it.
        let before: Vec<u8> = play.core.bus().ppu.oamdata.to_vec();
        play.core.run_frame(0, true);
        let after: Vec<u8> = play.core.bus().ppu.oamdata.to_vec();
        let ppu_rows: Vec<u8> = (8..16).map(|i| play.core.bus().ppu_bus_peek(0x3F00 + i)).collect();
        let dark = is_dark(prg, play.level, play.room);
        let lit = !(dark && ppu_rows[..] == background_palette(prg, play.level, false, true).concat()[8..]);
        let pic = room_picture(prg, play.level, play.room, play.state, lit);
        let pixels = room_pixels(&pic, &patterns[usize::from(play.level > 0)]);
        let screen = play.core.pixels().expect("rendered");
        let mut masked = vec![false; 256 * 240];
        for oam in [&before, &after] {
            for s in oam.chunks_exact(4) {
                if s[0] >= 0xEF {
                    continue;
                }
                let (y0, x0) = (usize::from(s[0]) + 1, usize::from(s[3]));
                for y in y0..(y0 + 16).min(240) {
                    for x in x0..(x0 + 8).min(256) {
                        masked[y * 256 + x] = true;
                    }
                }
            }
        }
        let mut bad = None;
        'scan: for y in 0..176 {
            for x in 0..256 {
                let sy = y + 64;
                if !masked[sy * 256 + x] && screen[sy * 256 + x] != pixels[y * 256 + x] {
                    bad = Some((x, y, pixels[y * 256 + x], screen[sy * 256 + x]));
                    break 'scan;
                }
            }
        }
        if let Some((x, y, ours, game)) = bad {
            failures.push(format!(
                "{name}: level {} room 0x{:02x}: pixel ({x}, {y}) decoded {ours:02X}, screen {game:02X}",
                play.level, play.room
            ));
        }
        checked[level] += 1;
    }
    assert!(checked.iter().all(|&n| n == 4), "rooms checked per level: {checked:?}");
    assert!(failures.is_empty(), "{} mismatches:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn level_rooms_are_disjoint_within_a_block() {
    let Some(rom) = rom() else { return };
    let prg = rom.prg();
    for levels in [1..=6u8, 7..=9u8] {
        let mut owner = [None; 128];
        for level in levels {
            let rooms = level_rooms(prg, level).unwrap();
            assert!(!rooms.is_empty(), "level {level} has no rooms");
            for room in rooms {
                if let Some(other) = owner[usize::from(room)].replace(level) {
                    panic!("room 0x{room:02x} is in levels {other} and {level}");
                }
            }
        }
    }
    assert_eq!(level_rooms(prg, 0).unwrap().len(), 128);
}

//! A room's monsters as animations (`video/DESIGN.md` phase 3): each object the game puts in the room, at its start
//! position for a chosen spawn configuration (`zelda::graphics::monsters`) or as a replay spawned it
//! (`crate::visits`), standing still and animating as it does in the game
//! (`zelda::graphics::sprites::idle_animation`), or as its spawn cloud at its fullest, held (`sprites::spawn_cloud`);
//! drawn from the level's own sprite patterns and the room's sprite palette.

use crate::canvas::{Animation, AnimationFrame};
use crate::{Image, Render};
use zcore::machine::PALETTE;
use zelda::graphics::monsters::{Monster, SpawnConfig, room_monsters};
use zelda::graphics::sprites::{
    SPAWN_CLOUD_IMAGES, Sprite, idle_animation, spawn_cloud, sprite_palette, sprite_patterns,
};
use zelda::graphics::{PatternTable, background_patterns};

/// Where the play area starts on the screen: a sprite's room Y is its screen top row minus this.
const PLAY_AREA_TOP: i32 = 0x40;

/// One monster's animation and where its top-left corner sits in the room (room pixels; may lie outside the room).
#[derive(Clone, Debug)]
pub struct MonsterAnimation {
    pub monster: Monster,
    pub x: i32,
    pub y: i32,
    pub animation: Animation,
}

/// What sprites are drawn from: the sprite pattern table ($0000), the background one ($1000, for the few odd tiles),
/// and the room's sprite palette (NES colour indices).
struct SpriteSource {
    sprites: PatternTable,
    background: PatternTable,
    palette: [[u8; 4]; 4],
}

/// A sprite's top-left corner in room pixels.
fn sprite_origin(s: &Sprite) -> (i32, i32) {
    (i32::from(s.x), i32::from(s.y) + 1 - PLAY_AREA_TOP)
}

/// Draw `sprites` (OAM order: the first on top) into `image` whose top-left is room pixel `origin`.
fn draw_sprites(image: &mut Image, origin: (i32, i32), sprites: &[Sprite], source: &SpriteSource) {
    for s in sprites.iter().rev() {
        let table = if s.tile & 1 == 0 { &source.sprites } else { &source.background };
        let colors = source.palette[usize::from(s.attr & 3)];
        let (h_flip, v_flip) = (s.attr & 0x40 != 0, s.attr & 0x80 != 0);
        let (sx, sy) = sprite_origin(s);
        for row in 0..16i32 {
            let src_row = if v_flip { 15 - row } else { row };
            let tile = &table.0[usize::from(s.tile & 0xFE) + usize::from(src_row >= 8)];
            for col in 0..8i32 {
                let src_col = if h_flip { 7 - col } else { col };
                let v = tile[(src_row % 8 * 8 + src_col) as usize];
                if v == 0 {
                    continue;
                }
                let (x, y) = (sx + col - origin.0, sy + row - origin.1);
                if x < 0 || y < 0 || x >= image.width as i32 || y >= image.height as i32 {
                    continue;
                }
                let [r, g, b] = PALETTE[usize::from(colors[usize::from(v)] & 0x3F)];
                let i = (y as usize * image.width as usize + x as usize) * 4;
                image.rgba[i..i + 4].copy_from_slice(&[r, g, b, 255]);
            }
        }
    }
}

/// The monsters of a room for a spawn configuration, each that the game draws as an animation (a monster the game
/// does not draw at the room's start has none).
pub fn room_enemies(prg: &[u8], level: u8, room: u8, config: &SpawnConfig) -> Vec<MonsterAnimation> {
    monster_animations(prg, level, room, &room_monsters(prg, level, room, config))
}

/// `monsters` of a room, each that the game draws standing still and animating (`idle_animation`).
pub fn monster_animations(prg: &[u8], level: u8, room: u8, monsters: &[Monster]) -> Vec<MonsterAnimation> {
    let source = sprite_source(prg, level, room);
    monsters
        .iter()
        .filter_map(|m| {
            let frames = idle_animation(prg, level, m);
            animate(*m, frames.iter().map(|f| (&f.sprites[..], u32::from(f.duration.max(1)))), &source)
        })
        .collect()
}

/// The spawn clouds of `monsters` of a room: where each the game draws stands, its cloud at its fullest (the first
/// image, `Obj_AnimateMetastate`'s metastate 1), held.
pub fn cloud_animations(prg: &[u8], level: u8, room: u8, monsters: &[Monster]) -> Vec<MonsterAnimation> {
    let source = sprite_source(prg, level, room);
    monsters
        .iter()
        .filter(|m| m.visible)
        .filter_map(|m| {
            let cloud = spawn_cloud(prg, m.x, m.y, SPAWN_CLOUD_IMAGES[0]);
            animate(*m, std::iter::once((&cloud[..], 1)), &source)
        })
        .collect()
}

fn sprite_source(prg: &[u8], level: u8, room: u8) -> SpriteSource {
    SpriteSource {
        sprites: sprite_patterns(prg, level),
        background: background_patterns(prg, level == 0),
        palette: sprite_palette(prg, level, room),
    }
}

/// One monster's frames (sprites, duration) as an animation in the bounding box of every frame; None when nothing
/// is drawn.
fn animate<'a>(
    monster: Monster,
    frames: impl Iterator<Item = (&'a [Sprite], u32)> + Clone,
    source: &SpriteSource,
) -> Option<MonsterAnimation> {
    let all: Vec<&Sprite> = frames.clone().flat_map(|(s, _)| s).collect();
    if all.is_empty() {
        return None;
    }
    let x0 = all.iter().map(|s| sprite_origin(s).0).min().unwrap_or(0);
    let y0 = all.iter().map(|s| sprite_origin(s).1).min().unwrap_or(0);
    let x1 = all.iter().map(|s| sprite_origin(s).0 + 8).max().unwrap_or(0);
    let y1 = all.iter().map(|s| sprite_origin(s).1 + 16).max().unwrap_or(0);
    let (w, h) = ((x1 - x0) as u32, (y1 - y0) as u32);
    let animation = Animation {
        frames: frames
            .map(|(sprites, duration)| {
                let mut image = Image::new(w, h);
                draw_sprites(&mut image, (x0, y0), sprites, source);
                AnimationFrame { duration, render: Render { image, rooms: Vec::new() } }
            })
            .collect(),
    };
    Some(MonsterAnimation { monster, x: x0, y: y0, animation })
}

/// `sprites` (OAM order) drawn in the sprite patterns and palette of `level`'s `room`, cut to the box they cover
/// (each sprite 8 x 16); None when there are none.
pub fn sprites_image(prg: &[u8], level: u8, room: u8, sprites: &[Sprite]) -> Option<Image> {
    let x0 = sprites.iter().map(|s| sprite_origin(s).0).min()?;
    let y0 = sprites.iter().map(|s| sprite_origin(s).1).min()?;
    let x1 = sprites.iter().map(|s| sprite_origin(s).0 + 8).max()?;
    let y1 = sprites.iter().map(|s| sprite_origin(s).1 + 16).max()?;
    let mut image = Image::new((x1 - x0) as u32, (y1 - y0) as u32);
    draw_sprites(&mut image, (x0, y0), sprites, &sprite_source(prg, level, room));
    Some(image)
}

/// The monsters by name (`zelda::enums::enemy`'s, lower case with hyphens): what [`kind_named`] reads. Only those a
/// first-quest room's start places and draws (`every_monster_name_is_found_and_drawn`): not the Zora and the Armos
/// (no room object at the start: the Zora comes up later, an Armos is a tile until touched), the Lanmolas and the
/// Moldorm (their segments are drawn only once out), the gel or the red Keese (no room lists them at its start).
pub const MONSTER_NAMES: &[(&str, u8)] = {
    use zelda::enums::enemy::*;
    &[
        ("blue-lynel", BLUE_LYNEL),
        ("red-lynel", RED_LYNEL),
        ("blue-moblin", BLUE_MOBLIN),
        ("red-moblin", RED_MOBLIN),
        ("blue-goriya", BLUE_GORIYA),
        ("red-goriya", RED_GORIYA),
        ("red-octorok", RED_SLOW_OCTOROK),
        ("red-fast-octorok", RED_OCTOROK),
        ("blue-octorok", BLUE_SLOW_OCTOROK),
        ("blue-fast-octorok", BLUE_OCTOROK),
        ("red-darknut", RED_DARKNUT),
        ("blue-darknut", BLUE_DARKNUT),
        ("blue-tektite", BLUE_TEKTITE),
        ("red-tektite", RED_TEKTITE),
        ("blue-leever", BLUE_LEEVER),
        ("red-leever", RED_LEEVER),
        ("vire", VIRE),
        ("zol", ZOL),
        ("pols-voice", POLS_VOICE),
        ("like-like", LIKE_LIKE),
        ("peahat", PEAHAT),
        ("blue-keese", BLUE_KEESE),
        ("ghini", GHINI),
        ("blue-wizzrobe", BLUE_WIZZROBE),
        ("red-wizzrobe", RED_WIZZROBE),
        ("wallmaster", WALLMASTER),
        ("rope", ROPE),
        ("stalfos", STALFOS),
        ("bubble", BUBBLE),
        ("gibdo", GIBDO),
        ("dodongo", DODONGO),
        ("blue-gohma", BLUE_GOHMA),
        ("red-gohma", RED_GOHMA),
        ("digdogger", DIGDOGGER2),
        ("manhandla", MANHANDLA),
        ("aquamentus", AQUAMENTUS),
        ("ganon", GANON),
        ("gleeok", GLEEOK2),
        ("gleeok-three", GLEEOK3),
        ("gleeok-four", GLEEOK4),
        ("gleeok-head", GLEEOK_HEAD),
        ("patra", PATRA),
    ]
};

/// A monster type by its name ([`MONSTER_NAMES`]).
pub fn kind_named(name: &str) -> Option<u8> {
    MONSTER_NAMES.iter().find(|(n, _)| *n == name).map(|(_, k)| *k)
}

/// Monsters no room spawns, drawn in the room of another that makes them (a Gleeok's flying head: cut from its
/// neck), standing where that one starts.
const MADE_BY: [(u8, [u8; 4]); 1] = {
    use zelda::enums::enemy::*;
    [(GLEEOK_HEAD, [GLEEOK, GLEEOK2, GLEEOK3, GLEEOK4])]
};

/// The kinds whose objects in a room stand for a monster of `kind`: its own, else what makes it ([`MADE_BY`]).
fn stand_ins(kind: u8) -> Vec<u8> {
    MADE_BY.iter().find(|(k, _)| *k == kind).map_or_else(|| vec![kind], |(_, by)| by.to_vec())
}

/// The first room the game spawns a monster of `kind` in (or what makes it, [`MADE_BY`]): `level`'s own rooms first
/// (`zelda::graphics::levels::level_rooms`, in order; drawn in that level's palette), then levels 1-9's, then the
/// overworld's: (level, room).
pub fn home(prg: &[u8], kind: u8, level: Option<u8>) -> Option<(u8, u8)> {
    let kinds = stand_ins(kind);
    let order = level.into_iter().chain((1..=9u8).filter(|l| Some(*l) != level)).chain([0]);
    order
        .flat_map(|l| {
            let rooms = zelda::graphics::levels::level_rooms(prg, l).unwrap_or_default();
            rooms.into_iter().map(move |room| (l, room))
        })
        .find(|&(l, room)| {
            room_monsters(prg, l, room, &SpawnConfig::default()).iter().any(|m| kinds.contains(&m.kind))
        })
}

/// Monsters the game makes of several objects of one kind (Manhandla: a centre and four heads): drawn whole.
const MADE_OF_PARTS: [u8; 1] = [zelda::enums::enemy::MANHANDLA];

/// A monster of `kind` as the game draws it standing in `room` of `level` (that room's sprite patterns and palette),
/// animating as it does there (a monster of parts, all of them, each on its own clock; one no room spawns, where
/// what makes it stands); None when the room has none or the game draws none.
pub fn monster(prg: &[u8], kind: u8, level: u8, room: u8) -> Option<Animation> {
    let kinds = stand_ins(kind);
    let all = room_monsters(prg, level, room, &SpawnConfig::default());
    let ours = all.into_iter().filter(|m| kinds.contains(&m.kind)).map(|m| Monster { kind, visible: true, ..m });
    let shown: Vec<Monster> = if MADE_OF_PARTS.contains(&kind) { ours.collect() } else { ours.take(1).collect() };
    let parts = monster_animations(prg, level, room, &shown);
    match parts.len() {
        0 => None,
        1 => parts.into_iter().next().map(|m| m.animation),
        _ => Some(together(&parts)),
    }
}

/// Animations drawn together where they stand: a frame wherever any of them changes, over their common period.
fn together(parts: &[MonsterAnimation]) -> Animation {
    let size = |a: &MonsterAnimation| {
        a.animation.frames.first().map_or((0, 0), |f| (f.render.image.width as i32, f.render.image.height as i32))
    };
    let x0 = parts.iter().map(|a| a.x).min().unwrap_or(0);
    let y0 = parts.iter().map(|a| a.y).min().unwrap_or(0);
    let x1 = parts.iter().map(|a| a.x + size(a).0).max().unwrap_or(0);
    let y1 = parts.iter().map(|a| a.y + size(a).1).max().unwrap_or(0);
    let gcd = |mut a: u64, mut b: u64| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let period = parts.iter().map(|a| a.animation.period().max(1)).fold(1, |p, q| p / gcd(p, q) * q).min(3600);
    let mut cuts: Vec<u64> = Vec::new();
    for a in parts {
        let p = a.animation.period().max(1);
        let mut at = 0u64;
        let mut starts: Vec<u64> = Vec::with_capacity(a.animation.frames.len());
        for f in &a.animation.frames {
            starts.push(at);
            at += u64::from(f.duration);
        }
        for k in 0..period.div_ceil(p) {
            cuts.extend(starts.iter().map(|s| k * p + s).filter(|&t| t < period));
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    let frames = cuts
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let mut image = Image::new((x1 - x0) as u32, (y1 - y0) as u32);
            for a in parts {
                paste(&mut image, &a.animation.at(t).image, a.x - x0, a.y - y0);
            }
            let duration = u32::try_from(cuts.get(i + 1).copied().unwrap_or(period) - t).unwrap_or(u32::MAX);
            AnimationFrame { duration, render: Render { image, rooms: Vec::new() } }
        })
        .collect();
    Animation { frames }
}

/// Draw `src` over `dst` with its top-left at (`x`, `y`).
fn paste(dst: &mut Image, src: &Image, x: i32, y: i32) {
    for sy in 0..src.height {
        for sx in 0..src.width {
            let (dx, dy) = (x + sx as i32, y + sy as i32);
            let p = src.pixel(sx, sy);
            if p[3] == 0 || dx < 0 || dy < 0 || dx >= dst.width as i32 || dy >= dst.height as i32 {
                continue;
            }
            let i = ((dy as u32 * dst.width + dx as u32) * 4) as usize;
            crate::canvas::over(&mut dst.rgba[i..i + 4], p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every name a scene may give is a monster some first-quest room spawns (or a Gleeok's head) and draws.
    #[test]
    fn every_monster_name_is_found_and_drawn() {
        let Some(bytes) = test_rom::bytes() else { return };
        let rom = zcore::Rom::from_ines(&bytes).unwrap();
        let mut missing = Vec::new();
        for &(name, kind) in MONSTER_NAMES {
            let drawn = home(rom.prg(), kind, None).and_then(|(level, room)| monster(rom.prg(), kind, level, room));
            match drawn {
                Some(a) if a.frames[0].render.image.rgba.chunks_exact(4).any(|p| p[3] == 255) => {}
                _ => missing.push(name),
            }
        }
        assert!(missing.is_empty(), "found nowhere or drawn blank: {missing:?}");
        assert_eq!(kind_named("triforce"), None);
    }

    /// A level named first is searched first, in its own rooms: Level 3's Manhandla in 3:0x4d, drawn whole (its
    /// centre and four heads, 48 x 48), Level 9's Ganon in 9:0x42.
    #[test]
    fn a_boss_is_found_in_the_level_named_and_drawn_whole() {
        let Some(bytes) = test_rom::bytes() else { return };
        let rom = zcore::Rom::from_ines(&bytes).unwrap();
        let manhandla = kind_named("manhandla").unwrap();
        assert_eq!(home(rom.prg(), manhandla, Some(3)), Some((3, 0x4D)));
        let whole = monster(rom.prg(), manhandla, 3, 0x4D).unwrap();
        let first = &whole.frames[0].render.image;
        assert_eq!((first.width, first.height), (48, 48));
        assert_eq!(home(rom.prg(), kind_named("ganon").unwrap(), Some(9)), Some((9, 0x42)));
        // Gleeok's flying head spawns in no room: it is drawn in Level 4's Gleeok room (4:0x13), a head, not the
        // 24 x 60 body and necks.
        let head = kind_named("gleeok-head").unwrap();
        assert_eq!(home(rom.prg(), head, Some(4)), Some((4, 0x13)));
        let drawn = monster(rom.prg(), head, 4, 0x13).unwrap();
        let first = &drawn.frames[0].render.image;
        assert!(first.width <= 16 && first.height <= 16, "{} x {}", first.width, first.height);
        assert!(first.rgba.chunks_exact(4).any(|p| p[3] == 255));
    }
}

/// What the highlights (`crate::highlight`) rest on: a frame's picture shows the sprites the game wrote to `$0200`
/// the frame before, and the objects' sprites predicted from the RAM before the frame (`draw_object` of
/// `obj_view`) are those.
#[cfg(test)]
mod picture_timing {
    use super::*;
    use std::sync::Arc;
    use zelda::graphics::sprites::{draw_object, obj_view};

    /// How many of `sprites`' opaque pixels the picture (palette indices) shows in their colour, of how many.
    fn agree(pixels: &[u8], sprites: &[Sprite], source: &SpriteSource) -> (usize, usize) {
        let mut image = Image::new(256, 240);
        // Origin at room pixel (0, -PLAY_AREA_TOP): screen coordinates, a sprite's top row at y + 1.
        draw_sprites(&mut image, (0, -PLAY_AREA_TOP), sprites, source);
        let (mut hit, mut all) = (0, 0);
        for (i, p) in image.rgba.chunks_exact(4).enumerate() {
            if p[3] != 0 {
                all += 1;
                hit += usize::from(PALETTE[usize::from(pixels[i] & 0x3F)] == p[..3]);
            }
        }
        (hit, all)
    }

    #[test]
    fn a_frame_shows_the_sprites_written_the_frame_before() {
        let Some(bytes) = test_rom::bytes() else { return };
        let rom = zcore::Rom::from_ines(&bytes).unwrap();
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../replays/2.0.1.2_d3first_single-run_single-network_136843f.tfreplay");
        let replay = replay::Replay::parse(std::fs::read(path).unwrap()).unwrap();
        let mut player = replay::Player::open(Arc::clone(&rom), replay, &|n| Err(std::io::Error::other(n.to_string())))
            .unwrap();
        // 3x4b's fight: three Zols, then their Gels.
        while player.frame() < 7360 {
            player.step(false).unwrap();
        }
        let source = sprite_source(rom.prg(), 3, 0x4b);
        let predict = |ram: &[u8; 0x800]| -> Vec<Sprite> {
            (1..=0x0B)
                .filter(|&s| ram[0x34F + s] != 0)
                .flat_map(|s| draw_object(rom.prg(), 3, &obj_view(ram, s)))
                .collect()
        };
        let table = |ram: &[u8; 0x800]| -> Vec<Sprite> {
            let records = ram[0x200..0x300].chunks_exact(4);
            records.map(|c| Sprite { y: c[0], tile: c[1], attr: c[2], x: c[3] }).filter(|s| s.y < 0xEF).collect()
        };
        let mut tally = [(0usize, 0usize); 4];
        for _ in 0..200 {
            let before = *player.nes().ram();
            player.step(true).unwrap();
            let after = *player.nes().ram();
            let pixels = player.nes().pixels().unwrap();
            for (k, sprites) in [table(&before), table(&after), predict(&before), predict(&after)].iter().enumerate() {
                let (hit, all) = agree(pixels, sprites, &source);
                tally[k] = (tally[k].0 + hit, tally[k].1 + all);
            }
        }
        let share = |(hit, all): (usize, usize)| hit as f64 / all.max(1) as f64;
        let [table_before, table_after, predicted_before, predicted_after] = tally.map(share);
        assert!(table_before > 0.98, "the table the frame before wrote: {table_before:.3}");
        assert!(table_after < table_before - 0.1, "the frame's own table: {table_after:.3}");
        assert!(predicted_before > predicted_after, "{predicted_before:.3} against {predicted_after:.3}");
    }
}

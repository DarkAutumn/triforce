//! A room's monsters as animations (`video/DESIGN.md` phase 3): each object the game puts in the room, at its start
//! position for a chosen spawn configuration (`zelda::graphics::monsters`) or as a replay spawned it
//! (`crate::visits`), standing still and animating as it does in the game
//! (`zelda::graphics::sprites::idle_animation`), or as its spawn cloud (`sprites::spawn_cloud`) looping; drawn from
//! the level's own sprite patterns and the room's sprite palette.

use crate::canvas::{Animation, AnimationFrame};
use crate::{Image, Render, ROOM_H, ROOM_W};
use zcore::machine::PALETTE;
use zelda::graphics::monsters::{Monster, SpawnConfig, room_monsters};
use zelda::graphics::sprites::{
    SPAWN_CLOUD_IMAGES, SPAWN_CLOUD_STEP, Sprite, idle_animation, spawn_cloud, sprite_palette, sprite_patterns,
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
            let frames = idle_animation(prg, level, room, m);
            animate(*m, frames.iter().map(|f| (&f.sprites[..], u32::from(f.duration.max(1)))), &source)
        })
        .collect()
}

/// The spawn clouds of `monsters` of a room: where each the game draws stands, its cloud, images 1-3 six frames each,
/// looping (`Obj_AnimateMetastate`).
pub fn cloud_animations(prg: &[u8], level: u8, room: u8, monsters: &[Monster]) -> Vec<MonsterAnimation> {
    let source = sprite_source(prg, level, room);
    monsters
        .iter()
        .filter(|m| m.visible)
        .filter_map(|m| {
            let clouds: Vec<Vec<Sprite>> = SPAWN_CLOUD_IMAGES.iter().map(|&i| spawn_cloud(prg, m.x, m.y, i)).collect();
            animate(*m, clouds.iter().map(|s| (&s[..], u32::from(SPAWN_CLOUD_STEP))), &source)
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

/// A room's monsters drawn into one room-sized picture at frame `t`: for tests and stills.
pub fn room_enemies_at(enemies: &[MonsterAnimation], t: u64) -> Image {
    let mut image = Image::new(ROOM_W, ROOM_H);
    for m in enemies {
        let frame = &m.animation.at(t).image;
        for y in 0..frame.height as i32 {
            for x in 0..frame.width as i32 {
                let (rx, ry) = (m.x + x, m.y + y);
                if rx < 0 || ry < 0 || rx >= ROOM_W as i32 || ry >= ROOM_H as i32 {
                    continue;
                }
                let px = frame.pixel(x as u32, y as u32);
                if px[3] != 0 {
                    let i = (ry as usize * ROOM_W as usize + rx as usize) * 4;
                    image.rgba[i..i + 4].copy_from_slice(&px);
                }
            }
        }
    }
    image
}

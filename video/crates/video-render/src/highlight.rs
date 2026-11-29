//! What the run was after, lit on the picture (`video/DESIGN.md` "Scenes"; the owner: the objective and its targets
//! as one, "so it's obvious watching the replay", rainbow-gold): each frame of an as-played replay, the targets its
//! TARGETS record steered Link to are found in the picture and drawn over it, `detail` times finer than the game.
//!
//! - A monster, a dropped item, the room's item (a monster may carry it), the whirlwind, Zelda: a ring around the
//!   sprites the game drew for that object, the sprite itself left alone. The picture of frame `f` shows the sprites
//!   the game wrote to `$0200` in frame `f - 1` (measured: 99.4% of their pixels on a fight, against 81.7% for the
//!   table frame `f` leaves), so the object's sprites are read from RAM as it stood before the frame
//!   (`zelda::graphics::sprites::draw_object` of the slot's `obj_view`, kept where that table holds them).
//! - A bombable wall: a ring on the edge of the hole its bombing opens (where the door's bombed face differs from
//!   its wall face, `zelda::graphics::layout::door_face`), before it is bombed.
//! - Stairs, a push block, a secret's spot (an Armos, a tree, a stone), a dock: their brightest colour turned gold
//!   (the stairs' white where they have it), the game's own drawing of them lit, no box.
//! - A cave mouth: a ring round its dark opening; where none is open yet (a rock wall to bomb), a ring on the
//!   16 x 16 square the mouth will be. A dock warp's or a stand's spot (no thing there): a ring on its square.
//!
//! Exits and the Wallmaster's lure are not lit (an edge, no thing to light), nor targets the reward prices but the
//! observation does not steer to (`reward-only`). A target holds from the decision that set it until the next
//! record or the next room (a ROOM event), and is drawn only on frames that show play (no scroll, no curtain).

use crate::Image;
use crate::canvas::{Live, LiveFrame};
use crate::replays::ReplayRender;
use replay::{Event, Names, Replay, Targets};
use serde_json::Value;
use std::sync::{Arc, Mutex};
use zcore::machine::PALETTE;
use zelda::graphics::sprites::{Sprite, draw_object, obj_view, sprite_patterns};
use zelda::graphics::{PatternTable, background_patterns};

const SCREEN_W: usize = 256;
const SCREEN_H: usize = 240;
/// The play area's first screen row.
const PLAY_TOP: i32 = 64;
/// The room item's object slot (asm:RoomItemId is `ObjDir+$13`).
const ROOM_ITEM_SLOT: usize = 0x13;
/// The whirlwind's object type (zelda-asm `bank1/whirlwind.asm`).
const WHIRLWIND: u8 = 0x2E;
/// Zelda's object type (asm:Zelda_Init: type $37, slot 1).
const ZELDA: u8 = 0x37;
/// `CurLevel`.
const CUR_LEVEL: usize = 0x10;
/// A colour's shade (red 3, green 6, blue 1 a step of 0-255) from which it is white (the NES's whites, $20 and $30,
/// some 2,500; the overworld's sand is 2,220).
const WHITE: u32 = 2400;

/// What a target is, found in the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// An object slot's sprites (a monster, a dropped item).
    Slot(u8),
    /// The room's item, wherever it is drawn (on the floor, carried by a monster).
    RoomItem,
    /// Every object of a type (the whirlwind, Zelda).
    Kind(u8),
    /// A bombable wall's hole on a side (direction index 0 E, 1 W, 2 S, 3 N).
    BombWall(usize),
    /// A tile's thing (column, row of the play area's 8-pixel grid, its 16 x 16 square's top-left).
    Tile(TileKind, i32, i32),
}

/// How a tile's thing is lit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileKind {
    /// Stairs, a push block, a secret's spot, a dock: its brightest colour.
    Bright,
    /// A cave mouth: round its dark opening.
    Mouth,
    /// A spot with nothing drawn there: a ring on its square.
    Spot,
}

/// The direction index of a side's name (`N`, `S`, `W`, `E`), as `door_face` takes it.
fn side(name: &str) -> Option<usize> {
    ["E", "W", "S", "N"].iter().position(|d| *d == name)
}

/// The targets of a TARGETS record, by its replay's names (META `tables`); the reward-only ones left out.
pub fn targets(names: &Names, record: &Targets) -> Vec<Target> {
    let mut out = Vec::new();
    for t in record.targets.iter().filter(|t| t.flags & replay::TARGET_REWARD_ONLY == 0) {
        let (role, fields) = names.target(t);
        let int = |k: &str| fields.get(k).and_then(Value::as_i64);
        let tile = || Some((int("col")? as i32, int("row")? as i32));
        let target = match role.as_str() {
            "monster" | "item" => int("slot").map(|s| Target::Slot(s as u8)),
            "treasure" => Some(Target::RoomItem),
            "whirlwind" => Some(Target::Kind(WHIRLWIND)),
            "zelda" => Some(Target::Kind(ZELDA)),
            "bomb-wall" => fields.get("dir").and_then(Value::as_str).and_then(side).map(Target::BombWall),
            "stairs" | "push-block" | "secret" | "dock" => tile().map(|(c, r)| Target::Tile(TileKind::Bright, c, r)),
            "cave" => tile().map(|(c, r)| Target::Tile(TileKind::Mouth, c, r)),
            "dock-warp" | "stand" => tile().map(|(c, r)| Target::Tile(TileKind::Spot, c, r)),
            _ => None,
        };
        if let Some(target) = target
            && !out.contains(&target)
        {
            out.push(target);
        }
    }
    out
}

/// A replay's targets over time: each TARGETS record and the frames the room changed (ROOM events).
#[derive(Debug)]
pub struct Targeting {
    records: Vec<(u32, Vec<Target>)>,
    rooms: Vec<u32>,
}

impl Targeting {
    /// Read from a replay (its META names the roles).
    pub fn of(replay: &Replay) -> anyhow::Result<Targeting> {
        let names = Names::of(&replay.meta()?);
        let records = replay
            .targets()
            .map(|r| r.map(|r| (r.frame, targets(&names, &r))))
            .collect::<Result<Vec<_>, _>>()?;
        let rooms = replay
            .events()
            .filter_map(|e| match e {
                Ok(e) => matches!(e.event, Event::Room { .. }).then_some(Ok(e.frame)),
                Err(e) => Some(Err(e)),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Targeting { records, rooms })
    }

    /// The targets at replay frame `f`: the last record's at or before it, unless the room changed since.
    pub fn at(&self, f: u32) -> &[Target] {
        let i = self.records.partition_point(|(at, _)| *at <= f);
        let Some((at, targets)) = i.checked_sub(1).map(|i| &self.records[i]) else { return &[] };
        let room = self.rooms.partition_point(|r| *r <= f).checked_sub(1).map(|i| self.rooms[i]);
        if room.is_some_and(|r| r > *at) { &[] } else { targets }
    }
}

/// How a mark is drawn: a ring outside it (the thing itself left alone), a ring on its edge, or the mask filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Around,
    Edge,
    Fill,
}

/// One lit thing: screen pixels (`mask`, `w` x `h` from `x`, `y`) and how they are drawn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mark {
    pub style: Style,
    pub x: i32,
    pub y: i32,
    pub w: usize,
    pub h: usize,
    pub mask: Vec<bool>,
}

impl Mark {
    /// The mark of the screen pixels `pixels`; None when there are none.
    fn of(style: Style, pixels: &[(i32, i32)]) -> Option<Mark> {
        let x0 = pixels.iter().map(|p| p.0).min()?;
        let y0 = pixels.iter().map(|p| p.1).min()?;
        let w = (pixels.iter().map(|p| p.0).max()? - x0 + 1) as usize;
        let h = (pixels.iter().map(|p| p.1).max()? - y0 + 1) as usize;
        let mut mask = vec![false; w * h];
        for &(x, y) in pixels {
            mask[(y - y0) as usize * w + (x - x0) as usize] = true;
        }
        Some(Mark { style, x: x0, y: y0, w, h, mask })
    }
}

/// The OAM records of a `$0200` table that are on screen.
fn oam(ram: &[u8; 0x800]) -> Vec<Sprite> {
    let (records, _) = ram[0x200..0x300].as_chunks::<4>();
    records.iter().map(|&[y, tile, attr, x]| Sprite { y, tile, attr, x }).filter(|s| s.y < 0xEF).collect()
}

/// The sprites `table` holds for the object at (`x`, `y`) drawn alone on its row (a dropped item, the room's item,
/// the whirlwind, Zelda): on its row or a pixel off, from 8 to its left to 16 to its right; Link's own pair (at his
/// `ObjX`, `ObjY` in `ram`, standing on an item he is about to take) left out.
fn near(table: &[Sprite], ram: &[u8; 0x800], x: u8, y: u8) -> Vec<Sprite> {
    let (lx, ly) = (ram[0x70], ram[0x84]);
    table
        .iter()
        .filter(|s| s.y.wrapping_sub(y).wrapping_add(1) <= 2 && s.x.wrapping_sub(x).wrapping_add(8) < 24)
        .filter(|s| !(s.y == ly && (s.x == lx || s.x == lx.wrapping_add(8))))
        .copied()
        .collect()
}

/// What marks are found and drawn with: the ROM's pattern tables.
pub struct Painter {
    /// Sprite pattern tables by level (0 the overworld, 1-9).
    sprites: Vec<PatternTable>,
    /// Background pattern tables: the overworld's, the dungeons'.
    background: [PatternTable; 2],
    /// Each side's bombed hole (direction index): the screen pixels where the door's bombed face differs from its
    /// wall face.
    holes: [Vec<(i32, i32)>; 4],
}

impl std::fmt::Debug for Painter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Painter")
    }
}

impl Painter {
    pub fn new(prg: &[u8]) -> Painter {
        let dungeon = background_patterns(prg, false);
        let holes = std::array::from_fn(|dir| {
            let face = |face| zelda::graphics::layout::door_face(prg, dir, face);
            let (wall, hole) = (face(4), face(5));
            let mut pixels = Vec::new();
            for (((col, row), a), (_, b)) in wall.iter().zip(&hole) {
                let (ta, tb) = (&dungeon.0[usize::from(*a)], &dungeon.0[usize::from(*b)]);
                for p in 0..64 {
                    if ta[p] != tb[p] {
                        pixels.push((*col as i32 * 8 + (p % 8) as i32, PLAY_TOP + *row as i32 * 8 + (p / 8) as i32));
                    }
                }
            }
            pixels
        });
        Painter {
            sprites: (0..=9).map(|level| sprite_patterns(prg, level)).collect(),
            background: [background_patterns(prg, true), dungeon],
            holes,
        }
    }

    /// The screen pixels `sprites` draw (each 8 x 16, its top row `y + 1`), with the level's pattern tables.
    fn sprite_pixels(&self, level: u8, sprites: &[Sprite]) -> Vec<(i32, i32)> {
        let level = usize::from(level.min(9));
        let mut pixels = Vec::new();
        for s in sprites {
            let table = if s.tile & 1 == 0 { &self.sprites[level] } else { &self.background[usize::from(level != 0)] };
            let (h_flip, v_flip) = (s.attr & 0x40 != 0, s.attr & 0x80 != 0);
            for row in 0..16usize {
                let src_row = if v_flip { 15 - row } else { row };
                let tile = &table.0[usize::from(s.tile & 0xFE) + usize::from(src_row >= 8)];
                for col in 0..8usize {
                    let src_col = if h_flip { 7 - col } else { col };
                    if tile[src_row % 8 * 8 + src_col] != 0 {
                        pixels.push((i32::from(s.x) + col as i32, i32::from(s.y) + 1 + row as i32));
                    }
                }
            }
        }
        pixels.retain(on_screen);
        pixels
    }

    /// The marks of `targets` on a frame: `before` the RAM the frame started from (whose `$0200` table the picture
    /// shows), `pixels` its picture (palette indices).
    pub fn find(&self, prg: &[u8], before: &[u8; 0x800], pixels: &[u8], targets: &[Target]) -> Vec<Mark> {
        let level = before[CUR_LEVEL];
        let table = oam(before);
        let slot_sprites = |slot: usize| -> Vec<Sprite> {
            let view = obj_view(before, slot);
            if view.kind == 0 {
                return Vec::new();
            }
            let drawn: Vec<Sprite> = draw_object(prg, level, &view)
                .into_iter()
                .filter(|p| table.iter().any(|s| (s.x, s.y, s.tile) == (p.x, p.y, p.tile)))
                .collect();
            if drawn.is_empty() { near(&table, before, view.x, view.y) } else { drawn }
        };
        let mut marks = Vec::new();
        for &target in targets {
            let mark = match target {
                Target::Slot(slot) if (1..=0x12).contains(&slot) => {
                    Mark::of(Style::Around, &self.sprite_pixels(level, &slot_sprites(usize::from(slot))))
                }
                Target::Slot(_) => None,
                Target::RoomItem => {
                    let (x, y) = (before[0x70 + ROOM_ITEM_SLOT], before[0x84 + ROOM_ITEM_SLOT]);
                    Mark::of(Style::Around, &self.sprite_pixels(level, &near(&table, before, x, y)))
                }
                Target::Kind(kind) => {
                    let sprites: Vec<Sprite> =
                        (1..=0x0B).filter(|&s| before[0x34F + s] == kind).flat_map(slot_sprites).collect();
                    Mark::of(Style::Around, &self.sprite_pixels(level, &sprites))
                }
                Target::BombWall(dir) if level != 0 => Mark::of(Style::Edge, &self.holes[dir]),
                Target::BombWall(_) => None,
                Target::Tile(kind, col, row) => self.tile(kind, col, row, level, pixels),
            };
            marks.extend(mark);
        }
        marks
    }

    /// The mark of a tile's thing: its picture's pixels in the 16 x 16 square at play-area tile (`col`, `row`).
    fn tile(&self, kind: TileKind, col: i32, row: i32, level: u8, pixels: &[u8]) -> Option<Mark> {
        let tile: Vec<(i32, i32)> = square(col, row).collect();
        let shade = |&(x, y): &(i32, i32)| -> u32 {
            let [r, g, b] = PALETTE[usize::from(pixels[y as usize * SCREEN_W + x as usize] & 0x3F)];
            u32::from(r) * 3 + u32::from(g) * 6 + u32::from(b)
        };
        let pick = |keep: &dyn Fn(u32) -> bool| {
            tile.iter().copied().filter(|p| keep(shade(p))).collect::<Vec<_>>()
        };
        // On the overworld a thing stands on ground: the commonest colour of the ring just outside its square.
        let ground = (level == 0).then(|| {
            let (x0, y0) = (col * 8 - 1, PLAY_TOP + row * 8 - 1);
            let ring = (0..18).flat_map(|i| [(x0 + i, y0), (x0 + i, y0 + 17), (x0, y0 + i), (x0 + 17, y0 + i)]);
            let mut counts = std::collections::HashMap::<u32, usize>::new();
            for p in ring.filter(on_screen) {
                *counts.entry(shade(&p)).or_default() += 1;
            }
            counts.into_iter().max_by_key(|&(s, n)| (n, s)).map(|(s, _)| s)
        });
        let thing = pick(&|s| Some(s) != ground.flatten());
        let darkest = thing.iter().map(shade).min();
        match kind {
            // Its white where it has white (overworld stairs), else all of the thing but its darkest lines.
            TileKind::Bright if thing.iter().any(|p| shade(p) >= WHITE) => {
                Mark::of(Style::Fill, &pick(&|s| s >= WHITE))
            }
            // Nothing there apart from its ground (a pond's spot, an Armos walked off): a ring on its spot.
            TileKind::Bright if thing.is_empty() => Mark::of(Style::Edge, &tile),
            TileKind::Bright => {
                let lit: Vec<_> = thing.iter().copied().filter(|p| Some(shade(p)) > darkest).collect();
                Mark::of(Style::Fill, if lit.is_empty() { &thing } else { &lit })
            }
            // An open mouth: mostly black; else the 16 x 16 opening a wall's bombing will make.
            TileKind::Mouth => {
                let black = pick(&|s| s < 200);
                let open = black.len() * 2 >= tile.len();
                if open { Mark::of(Style::Around, &black) } else { Mark::of(Style::Edge, &tile) }
            }
            TileKind::Spot => Mark::of(Style::Edge, &tile),
        }
    }
}

/// Whether a screen pixel is in the play area.
fn on_screen(&(x, y): &(i32, i32)) -> bool {
    (0..SCREEN_W as i32).contains(&x) && (PLAY_TOP..SCREEN_H as i32).contains(&y)
}

/// The screen pixels of the 16 x 16 square whose top-left is play-area tile (`col`, `row`), on screen.
fn square(col: i32, row: i32) -> impl Iterator<Item = (i32, i32)> {
    let (x0, y0) = (col * 8, PLAY_TOP + row * 8);
    (0..16).flat_map(move |dy| (0..16).map(move |dx| (x0 + dx, y0 + dy))).filter(on_screen)
}

/// Gold, and the colours travelling through it: `(x, y)` in game pixels, `t` in frames.
pub fn rainbow_gold(x: f32, y: f32, t: f32) -> [f32; 3] {
    const GOLD: [f32; 3] = [255.0, 200.0, 48.0];
    let s = (x + 0.6 * y) / 28.0 - t / 50.0;
    let band = (0.5 + 0.5 * (std::f32::consts::TAU * s).cos()).powi(3);
    let hue = (s * 0.37 + t / 300.0).rem_euclid(1.0);
    let rainbow = hsv(hue, 0.85, 1.0);
    std::array::from_fn(|i| GOLD[i] + (rainbow[i] - GOLD[i]) * 0.7 * band)
}

fn hsv(h: f32, s: f32, v: f32) -> [f32; 3] {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    let [r, g, b] = match i as i32 % 6 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    };
    [r * 255.0, g * 255.0, b * 255.0]
}

/// Game pixels a ring reaches out from what it surrounds: solid to `SOLID`, fading to nothing at `GLOW`.
const SOLID: f32 = 1.5;
const GLOW: f32 = 3.2;
/// An edge ring's half-width: solid to `EDGE_SOLID` either side of the edge, fading to nothing at `EDGE_GLOW`.
const EDGE_SOLID: f32 = 0.8;
const EDGE_GLOW: f32 = 1.9;

/// The distance (in grid cells) from each cell of a `w` x `h` grid to the nearest cell where `inside` holds (0
/// there): a two-pass chamfer transform (steps 1 and the diagonal's square root of 2).
fn distances(w: usize, h: usize, inside: impl Fn(usize, usize) -> bool) -> Vec<f32> {
    const D: f32 = std::f32::consts::SQRT_2;
    let mut d: Vec<f32> = (0..w * h).map(|i| if inside(i % w, i / w) { 0.0 } else { f32::INFINITY }).collect();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut v = d[i];
            if x > 0 {
                v = v.min(d[i - 1] + 1.0);
            }
            if y > 0 {
                v = v.min(d[i - w] + 1.0);
                if x > 0 {
                    v = v.min(d[i - w - 1] + D);
                }
                if x + 1 < w {
                    v = v.min(d[i - w + 1] + D);
                }
            }
            d[i] = v;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            let mut v = d[i];
            if x + 1 < w {
                v = v.min(d[i + 1] + 1.0);
            }
            if y + 1 < h {
                v = v.min(d[i + w] + 1.0);
                if x + 1 < w {
                    v = v.min(d[i + w + 1] + D);
                }
                if x > 0 {
                    v = v.min(d[i + w - 1] + D);
                }
            }
            d[i] = v;
        }
    }
    d
}

/// How opaque a ring is at distance `d` from its line: 1 to `solid`, nothing past `glow`.
fn ring(d: f32, solid: f32, glow: f32) -> f32 {
    if d <= solid { 1.0 } else if d >= glow { 0.0 } else { (1.0 - (d - solid) / (glow - solid)).powi(2) }
}

/// `marks` drawn at frame `t`, `detail` image pixels a game pixel: the image of the box they reach and its
/// top-left in those pixels; None when there are none.
pub fn paint(marks: &[Mark], t: u64, detail: u32) -> Option<(Image, i32, i32)> {
    let margin = GLOW.ceil() as i32 + 1;
    let x0 = marks.iter().map(|m| m.x).min()? - margin;
    let y0 = marks.iter().map(|m| m.y).min()? - margin;
    let x1 = marks.iter().map(|m| m.x + m.w as i32).max()? + margin;
    let y1 = marks.iter().map(|m| m.y + m.h as i32).max()? + margin;
    let (x0, y0, x1, y1) = (x0.max(0), y0.max(0), x1.min(SCREEN_W as i32), y1.min(SCREEN_H as i32));
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let d = detail as usize;
    let df = detail as f32;
    let (iw, ih) = ((x1 - x0) as usize * d, (y1 - y0) as usize * d);
    let mut alpha = vec![0f32; iw * ih];
    for m in marks {
        // The mark's grid, with room for its ring, in image pixels.
        let (gx0, gy0) = (m.x - margin, m.y - margin);
        let (gw, gh) = ((m.w + 2 * margin as usize) * d, (m.h + 2 * margin as usize) * d);
        let inside = |x: usize, y: usize| {
            let (mx, my) = ((x / d) as i32 - margin, (y / d) as i32 - margin);
            mx >= 0 && my >= 0 && (mx as usize) < m.w && (my as usize) < m.h && m.mask[my as usize * m.w + mx as usize]
        };
        let a_of: Box<dyn Fn(usize, usize, usize) -> f32> = match m.style {
            Style::Fill => Box::new(|x, y, _| if inside(x, y) { 1.0 } else { 0.0 }),
            Style::Around => {
                let out = distances(gw, gh, inside);
                Box::new(move |x, y, i| if inside(x, y) { 0.0 } else { ring(out[i] / df, SOLID, GLOW) })
            }
            Style::Edge => {
                let out = distances(gw, gh, inside);
                let into = distances(gw, gh, |x, y| !inside(x, y));
                Box::new(move |x, y, i| {
                    let e = if inside(x, y) { into[i] } else { out[i] } / df;
                    ring(e, EDGE_SOLID, EDGE_GLOW)
                })
            }
        };
        for gy in 0..gh {
            let iy = (gy0 - y0) * d as i32 + gy as i32;
            if iy < 0 || iy >= ih as i32 {
                continue;
            }
            for gx in 0..gw {
                let ix = (gx0 - x0) * d as i32 + gx as i32;
                if ix < 0 || ix >= iw as i32 {
                    continue;
                }
                let a = a_of(gx, gy, gy * gw + gx);
                let o = &mut alpha[iy as usize * iw + ix as usize];
                *o = o.max(a);
            }
        }
    }
    let mut image = Image::new(iw as u32, ih as u32);
    let tf = t as f32;
    for (i, a) in alpha.iter().enumerate() {
        if *a <= 0.0 {
            continue;
        }
        let (x, y) = ((i % iw) as f32 / df + x0 as f32, (i / iw) as f32 / df + y0 as f32);
        let c = rainbow_gold(x, y, tf);
        image.rgba[i * 4..i * 4 + 4]
            .copy_from_slice(&[c[0] as u8, c[1] as u8, c[2] as u8, (a * 255.0).round() as u8]);
    }
    Some((image, x0 * detail as i32, y0 * detail as i32))
}

/// The highlights of an as-played replay, a live render: what its render's frame `t` was after, lit, `detail` times
/// finer than the game. Frame `t` is the replay render's frame `t`.
pub struct Highlights {
    replay: Arc<ReplayRender>,
    detail: u32,
    last: Mutex<Option<(u64, Option<LiveFrame>)>>,
}

impl std::fmt::Debug for Highlights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Highlights({:?}, detail {})", self.replay, self.detail)
    }
}

impl Highlights {
    /// `replay` must find its marks ([`ReplayRender::open`] with highlights, as played).
    pub fn new(replay: Arc<ReplayRender>, detail: u32) -> anyhow::Result<Highlights> {
        anyhow::ensure!(replay.highlights(), "the replay was not opened to find what it was after");
        Ok(Highlights { replay, detail: detail.max(1), last: Mutex::new(None) })
    }

    fn frame(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        let mut last = self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((at, frame)) = last.as_ref()
            && *at == t
        {
            return Ok(frame.clone());
        }
        let marks = self.replay.marks(t)?;
        let frame = paint(&marks, t, self.detail).map(|(image, x, y)| LiveFrame { image: Arc::new(image), x, y });
        *last = Some((t, frame.clone()));
        Ok(frame)
    }
}

impl Live for Highlights {
    fn size(&self) -> (u32, u32) {
        (SCREEN_W as u32, SCREEN_H as u32)
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        self.frame(t)
    }

    fn place(&self, t: u64) -> anyhow::Result<Option<(i32, i32, u32, u32)>> {
        Ok(self.frame(t)?.map(|f| (f.x, f.y, f.image.width, f.image.height)))
    }

    fn detail(&self) -> u32 {
        self.detail
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ring_goes_round_a_thing_and_leaves_it_alone() {
        let mark = Mark::of(Style::Around, &[(100, 100), (101, 100), (100, 101), (101, 101)]).unwrap();
        let (image, x, y) = paint(&[mark], 0, 4).unwrap();
        let at = |gx: f32, gy: f32| {
            let (ix, iy) = (((gx * 4.0) as i32 - x) as u32, ((gy * 4.0) as i32 - y) as u32);
            image.pixel(ix, iy)[3]
        };
        assert_eq!(at(100.5, 100.5), 0, "the thing itself is left alone");
        assert_eq!(at(99.5, 100.5), 255, "a pixel to its left is ring");
        assert_eq!(at(102.5, 100.5), 255, "half a pixel to its right too");
        let margin = GLOW.ceil() as u32 + 1;
        assert_eq!(image.width, (2 + 2 * margin) * 4, "the box reaches past the glow each side");
        let far = 102.0 + GLOW + 0.5;
        assert!(far < 102.0 + margin as f32);
        assert_eq!(at(far, 100.5), 0, "nothing past the glow");
    }

    #[test]
    fn rainbow_gold_is_mostly_gold_and_moves() {
        let gold = |c: [f32; 3]| c[0] > 200.0 && c[1] > 150.0 && c[2] < 120.0;
        let samples: Vec<[f32; 3]> = (0..100).map(|i| rainbow_gold(i as f32 * 3.0, 0.0, 0.0)).collect();
        let golden = samples.iter().filter(|c| gold(**c)).count();
        assert!(golden > 50, "{golden} of 100 gold");
        assert!(golden < 100, "colours pass through it");
        assert_ne!(rainbow_gold(10.0, 10.0, 0.0), rainbow_gold(10.0, 10.0, 10.0), "it moves");
    }

    #[test]
    fn a_target_holds_until_the_room_changes() {
        let targeting = Targeting {
            records: vec![(100, vec![Target::Slot(1)]), (200, vec![Target::Slot(2)])],
            rooms: vec![50, 150, 210],
        };
        assert_eq!(targeting.at(90), &[] as &[Target]);
        assert_eq!(targeting.at(120), &[Target::Slot(1)]);
        assert_eq!(targeting.at(160), &[] as &[Target], "a new room, no record made in it yet");
        assert_eq!(targeting.at(205), &[Target::Slot(2)]);
        assert_eq!(targeting.at(220), &[] as &[Target]);
    }
}

/// The full run of 2.0.1.2 lit: a fight's monsters ringed, the stairs and a wall to bomb found, nothing while the
/// picture shows no play.
#[cfg(test)]
mod on_the_run {
    use super::*;
    use crate::replays::{ReplayMode, Skips};

    #[test]
    fn the_run_lights_what_it_is_after() {
        let Some(bytes) = test_rom::bytes() else { return };
        let rom = zcore::Rom::from_ines(&bytes).unwrap();
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../replays/2.0.1.2_d3first_single-run_single-network_136843f.tfreplay");
        let start = 7300;
        let render = ReplayRender::open(rom, std::fs::read(path).unwrap(), ReplayMode::AsPlayed, Skips::default(), start)
            .unwrap()
            .highlighting()
            .unwrap();
        let marks = |f: u32| render.marks(u64::from(f - start)).unwrap();
        // 3x4b, FIGHT: three Zols, each ringed round its own sprites.
        let fight = marks(7400);
        assert_eq!(fight.len(), 3);
        assert!(fight.iter().all(|m| m.style == Style::Around && m.mask.iter().filter(|b| **b).count() > 40));
        // 3x69's stairs: turned gold, not boxed.
        let stairs = marks(10620);
        assert!(matches!(&stairs[..], [m] if m.style == Style::Fill && (m.x, m.y) == (208, 144)), "{stairs:?}");
        // 3x5b's east wall, to bomb: the edge of its hole.
        assert!(marks(12940).iter().any(|m| m.style == Style::Edge && m.x >= 224));
        // The recorder's tune with the item screen open: no play shown, nothing lit.
        assert!(marks(68560).is_empty());
    }
}

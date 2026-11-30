//! What the run was after, lit on the picture (`video/DESIGN.md` "Scenes"; the owner: the objective and its targets
//! as one, "so it's obvious watching the replay", rainbow-gold, "I don't want a gold box"): each frame of a replay,
//! the targets its TARGETS record steered Link to are found in the picture and drawn over it, `detail` times finer
//! than the game (as played over the screen; an overlay's over its play area where it is in the world, nothing over
//! the rows above it).
//!
//! - A monster, a dropped item, the room's treasure (on the floor, carried by a monster, a cave's ware), the
//!   whirlwind, Zelda: a ring around the sprites the game drew for that thing, the sprite itself left alone. The
//!   picture of frame `f` shows the sprites the game wrote to `$0200` in frame `f - 1` (asm:Nmi_Isr copies the page
//!   by DMA before the frame's update; measured 99.4% of a fight's sprite pixels, 81.7% for the frame's own table), so
//!   objects are read from RAM as it stood before the frame: an object's sprites are `draw_object` of its slot's
//!   `obj_view` kept where that table holds them; a thing drawn alone on its row (a dropped item, the room's item, a
//!   ware) the table's sprites there, less every object's and Link's own (a carrier's sprites are not the key's).
//! - A bombable wall: a ring on the edge of the hole its bombing opens (where the door's bombed face differs from
//!   its wall face, `zelda::graphics::layout::door_face`), before it is bombed.
//! - Stairs, a push block, a secret's thing (an Armos, a tree), a dock: turned gold, their white where they have it,
//!   else all but their darkest lines (on the overworld, the thing apart from its ground: the commonest colour
//!   round its square); the sprites over the square are not the thing's.
//! - A cave mouth: a ring round its black; a rock wall still to bomb, the edge of the 16 x 16 opening it will be.
//! - A spot with nothing drawn there (a dock warp's, a stand's, a thing's that left): a ring round a disc on it.
//! - An exit (the owner: "a gold arrow in that direction"): a gold arrow pointing out, on the brick row Link walks
//!   through past the doorway (the tile row outside a door's face, `door_face`, at the middle of the side; the same
//!   place on the overworld, a cave's S side its opening); in a cellar over the top of the ladder that leads to the
//!   run's next room (`zelda::graphics::levels::cellar_ladder_x`).
//!
//! The Wallmaster's lure is not lit (no thing to light), nor targets the reward prices but the observation does not
//! steer to (`reward-only`). A target holds from the decision that set it until the next record or the next room (a
//! ROOM event), and is drawn only on frames that show play, in a room, a cave or a cellar ([`lights`]: not over the
//! item submenu, a scroll or a curtain).

use crate::Image;
use crate::canvas::{Live, LiveFrame};
use crate::replays::{ReplayMode, ReplayRender};
use replay::{Event, Names, Replay, Targets};
use serde_json::Value;
use std::sync::{Arc, Mutex};
use zcore::machine::PALETTE;
use zelda::graphics::sprites::{Sprite, draw_object, obj_view, sprite_patterns};
use zelda::graphics::{PatternTable, background_patterns};
use zelda::screen::{Hold, Screen};

const SCREEN_W: usize = 256;
const SCREEN_H: usize = 240;
/// The play area's first screen row.
const PLAY_TOP: i32 = 64;
/// The room item's object slot (asm:RoomItemId is `ObjDir+$13`).
const ROOM_ITEM_SLOT: usize = 0x13;
/// The monster slots `ObjType` covers.
const SLOTS: std::ops::RangeInclusive<usize> = 1..=0x0B;
/// The whirlwind's object type (zelda-asm `bank1/whirlwind.asm`).
const WHIRLWIND: u8 = 0x2E;
/// Zelda's object type (asm:Zelda_Init: type $37, slot 1).
const ZELDA: u8 = 0x37;
/// `CurLevel`, `GameMode`.
const CUR_LEVEL: usize = 0x10;
const GAME_MODE: usize = 0x12;
/// `RoomId`: the room (in a cellar, the cellar's).
const ROOM_ID: usize = 0xEB;
/// A cellar's game mode.
const CELLAR_MODE: u8 = 0x09;
/// `CaveItemIds`: a cave's three wares, left to right, the item id in bits 0-5 ($3F none); `Cave_WareXs` their X, on
/// row $98 (asm:Cave_DrawWares).
const CAVE_ITEM_IDS: usize = 0x422;
const CAVE_WARE_XS: [u8; 3] = [0x58, 0x78, 0x98];
const CAVE_WARE_Y: u8 = 0x98;
/// A colour's shade (red 3, green 6, blue 1 a step of 0-255) from which it is white (the NES's whites, $20 and $30,
/// some 2,500; the overworld's sand is 2,220).
const WHITE: u32 = 2400;
/// The finest a highlight is drawn: a 256 x 240 screen at 12 is 3072 x 2880.
pub const MAX_DETAIL: u32 = 12;

/// What a target is, found in the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// An object slot's sprites (a monster, a dropped item).
    Slot(u8),
    /// The room's treasure: its item id (None: a treasure the game has no id for), wherever it is drawn (on the
    /// floor, carried by a monster, a cave's ware).
    Treasure(Option<u8>),
    /// Every object of a type (the whirlwind, Zelda).
    Kind(u8),
    /// A bombable wall's hole on a side (direction index 0 E, 1 W, 2 S, 3 N).
    BombWall(usize),
    /// A tile's thing (column, row of the play area's 8-pixel grid, its 16 x 16 square's top-left).
    Tile(TileKind, i32, i32),
    /// The way out on a side (direction index), and the room it leads to when the record names it.
    Exit(usize, Option<u8>),
}

/// How a tile's thing is lit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileKind {
    /// Stairs, a push block, a secret's thing, a dock: turned gold.
    Bright,
    /// A cave mouth: round its black.
    Mouth,
    /// A spot with nothing drawn there: a ring round a disc on it.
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
        let tile = |kind| Some(Target::Tile(kind, int("col")? as i32, int("row")? as i32));
        let target = match role.as_str() {
            "monster" | "item" => int("slot").map(|s| Target::Slot(s as u8)),
            "treasure" => Some(Target::Treasure(
                fields.get("item").and_then(Value::as_str).and_then(zelda::objectives::treasure_item_id),
            )),
            "whirlwind" => Some(Target::Kind(WHIRLWIND)),
            "zelda" => Some(Target::Kind(ZELDA)),
            "bomb-wall" => fields.get("dir").and_then(Value::as_str).and_then(side).map(Target::BombWall),
            "exit" => fields
                .get("dir")
                .and_then(Value::as_str)
                .and_then(side)
                .map(|s| Target::Exit(s, record.next_rooms.first().map(|r| r.room))),
            "stairs" | "push-block" | "secret" | "dock" => tile(TileKind::Bright),
            "cave" => tile(TileKind::Mouth),
            "dock-warp" | "stand" => tile(TileKind::Spot),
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

/// Whether a picture drawn with `screen` shows play to light: a room, a cave or a cellar played in, or held with the
/// play area still shown (the flute's tune, a candle's light, the pause, a potion's refill, the whirlwind); not the
/// item submenu, nor any other screen (a scroll, a curtain, the stairs, a death).
pub fn lights(screen: &Screen) -> bool {
    match screen {
        Screen::Play(hold) | Screen::Inside(_, hold) => *hold != Some(Hold::Submenu),
        _ => false,
    }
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

/// How a mark is drawn: a ring outside it (the thing itself left alone), a ring on its edge, the mask filled, or an
/// arrow in its box pointing to a side (direction index 0 E, 1 W, 2 S, 3 N).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Around,
    Edge,
    Fill,
    Arrow(usize),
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

/// The sprites `table` holds for a thing drawn alone at (`x`, `y`) (a dropped item, the room's item, a ware, the
/// whirlwind): on its row or a pixel off, from its X to 16 right of it, none of `others` (every object's own, Link's).
fn near(table: &[Sprite], others: &[Sprite], x: u8, y: u8) -> Vec<Sprite> {
    table
        .iter()
        .filter(|s| s.y.wrapping_sub(y).wrapping_add(1) <= 2 && s.x.wrapping_sub(x) < 16)
        .filter(|s| !others.contains(s))
        .copied()
        .collect()
}

/// What marks are found and drawn with: the ROM's pattern tables and the doors' bombed holes.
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
                for p in (0..64).filter(|&p| ta[p] != tb[p]) {
                    pixels.push((*col as i32 * 8 + (p % 8) as i32, PLAY_TOP + *row as i32 * 8 + (p / 8) as i32));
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
        if targets.is_empty() {
            return Vec::new();
        }
        let level = before[CUR_LEVEL];
        let table = oam(before);
        // Each object's sprites, as its draw routine wrote them and the table holds them.
        let objects: Vec<(usize, Vec<Sprite>)> = SLOTS
            .filter(|&slot| before[0x34F + slot] != 0)
            .map(|slot| {
                let drawn = draw_object(prg, level, &obj_view(before, slot));
                let shown = |p: &Sprite| table.iter().any(|s| (s.x, s.y, s.tile) == (p.x, p.y, p.tile));
                (slot, drawn.into_iter().filter(shown).collect())
            })
            .collect();
        // What a thing drawn alone is not: any object's sprites, Link's own pair.
        let (lx, ly) = (before[0x70], before[0x84]);
        let mut others: Vec<Sprite> = objects.iter().flat_map(|(_, s)| s.iter().copied()).collect();
        others.extend(table.iter().filter(|s| s.y == ly && (s.x == lx || s.x == lx.wrapping_add(8))));
        let slot_sprites = |slot: usize| -> Vec<Sprite> {
            match objects.iter().find(|(s, _)| *s == slot) {
                Some((_, drawn)) if !drawn.is_empty() => drawn.clone(),
                Some(_) => near(&table, &others, before[0x70 + slot], before[0x84 + slot]),
                None => Vec::new(),
            }
        };
        let around = |sprites: &[Sprite]| Mark::of(Style::Around, &self.sprite_pixels(level, sprites));
        let mut marks = Vec::new();
        for &target in targets {
            let mark = match target {
                Target::Slot(slot) if SLOTS.contains(&usize::from(slot)) => around(&slot_sprites(usize::from(slot))),
                Target::Slot(_) => None,
                Target::Treasure(item) => around(&self.treasure(before, &table, &others, item)),
                Target::Kind(kind) => {
                    let of_kind = SLOTS.filter(|&s| before[0x34F + s] == kind).flat_map(slot_sprites);
                    around(&of_kind.collect::<Vec<_>>())
                }
                Target::BombWall(dir) if level != 0 => Mark::of(Style::Edge, &self.holes[dir]),
                Target::BombWall(_) => None,
                Target::Exit(dir, next) => exit_mark(prg, before, dir, next),
                Target::Tile(kind, col, row) => {
                    let mut covered = vec![false; SCREEN_W * SCREEN_H];
                    for (x, y) in self.sprite_pixels(level, &table) {
                        covered[y as usize * SCREEN_W + x as usize] = true;
                    }
                    tile_mark(kind, col, row, level, pixels, &covered)
                }
            };
            marks.extend(mark);
        }
        marks
    }

    /// The sprites of the room's treasure: in a cave (game mode $0B or $0C, where slot $13 is the wares' cursor,
    /// asm:Cave_DrawWares) the ware whose item id is `item`; else what slot $13 draws
    /// (asm:Item_MoveAndDrawRoomItem, on a carrier asm:Item_DrawRoomItemOnMonster).
    fn treasure(&self, before: &[u8; 0x800], table: &[Sprite], others: &[Sprite], item: Option<u8>) -> Vec<Sprite> {
        if matches!(before[GAME_MODE], 0x0B | 0x0C) {
            let ids = &before[CAVE_ITEM_IDS..CAVE_ITEM_IDS + 3];
            return match (0..3).find(|&i| item == Some(ids[i] & 0x3F)) {
                Some(i) => near(table, others, CAVE_WARE_XS[i], CAVE_WARE_Y),
                None => Vec::new(),
            };
        }
        near(table, others, before[0x70 + ROOM_ITEM_SLOT], before[0x84 + ROOM_ITEM_SLOT])
    }
}

/// The mark of a tile's thing, from the picture's pixels in the 16 x 16 square at play-area tile (`col`, `row`) that
/// no sprite covers (`covered`, screen-sized): a sprite over the square is not the thing.
fn tile_mark(kind: TileKind, col: i32, row: i32, level: u8, pixels: &[u8], covered: &[bool]) -> Option<Mark> {
    let index = |&(x, y): &(i32, i32)| y as usize * SCREEN_W + x as usize;
    let tile: Vec<(i32, i32)> = square(col, row).collect();
    let bare: Vec<(i32, i32)> = tile.iter().copied().filter(|p| !covered[index(p)]).collect();
    let shade = |p: &(i32, i32)| -> u32 {
        let [r, g, b] = PALETTE[usize::from(pixels[index(p)] & 0x3F)];
        u32::from(r) * 3 + u32::from(g) * 6 + u32::from(b)
    };
    // On the overworld a thing stands on ground: the commonest colour of the ring just outside its square.
    let ground = (level == 0).then(|| {
        let (x0, y0) = (col * 8 - 1, PLAY_TOP + row * 8 - 1);
        let ring = (0..18).flat_map(|i| [(x0 + i, y0), (x0 + i, y0 + 17), (x0, y0 + i), (x0 + 17, y0 + i)]);
        let mut counts = std::collections::HashMap::<u32, usize>::new();
        for p in ring.filter(on_screen).filter(|p| !covered[index(p)]) {
            *counts.entry(shade(&p)).or_default() += 1;
        }
        counts.into_iter().max_by_key(|&(s, n)| (n, s)).map(|(s, _)| s)
    });
    let thing: Vec<(i32, i32)> = bare.iter().copied().filter(|p| Some(shade(p)) != ground.flatten()).collect();
    let (darkest, brightest) = (thing.iter().map(shade).min(), thing.iter().map(shade).max());
    match kind {
        // Its white where it has white (overworld stairs), else all of it but its darkest lines.
        TileKind::Bright if brightest >= Some(WHITE) => {
            Mark::of(Style::Fill, &thing.iter().copied().filter(|p| shade(p) >= WHITE).collect::<Vec<_>>())
        }
        TileKind::Bright if brightest > darkest => {
            Mark::of(Style::Fill, &thing.iter().copied().filter(|p| Some(shade(p)) > darkest).collect::<Vec<_>>())
        }
        // An open mouth: mostly black; else the 16 x 16 opening a wall's bombing will make.
        TileKind::Mouth => {
            let black: Vec<(i32, i32)> = bare.iter().copied().filter(|p| shade(p) < 200).collect();
            if black.len() * 2 >= tile.len() { Mark::of(Style::Around, &black) } else { Mark::of(Style::Edge, &tile) }
        }
        // Nothing there to light (a spot, a thing gone, one colour all over): a disc on its spot.
        TileKind::Bright | TileKind::Spot => Mark::of(Style::Edge, &disc(col, row)),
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

/// The screen pixels of the disc in that square (radius 6, its centre the square's).
fn disc(col: i32, row: i32) -> Vec<(i32, i32)> {
    let (cx, cy) = (col * 8 + 8, PLAY_TOP + row * 8 + 8);
    square(col, row).filter(|&(x, y)| (x - cx) * (x - cx) + (y - cy) * (y - cy) <= 36).collect()
}

/// Gold, and the colours travelling through it: `(x, y)` in game pixels, `t` in frames.
pub fn rainbow_gold(x: f32, y: f32, t: f32) -> [f32; 3] {
    const GOLD: [f32; 3] = [255.0, 200.0, 48.0];
    const STEPS: usize = 512;
    // The band's strength over one period of `s`, the rainbow over one turn of the hue: a frame colours each pixel
    // it lights, so both are looked up.
    static TABLES: std::sync::OnceLock<(Vec<f32>, Vec<[f32; 3]>)> = std::sync::OnceLock::new();
    let (bands, hues) = TABLES.get_or_init(|| {
        let at = |i: usize| i as f32 / STEPS as f32;
        let bands = (0..STEPS).map(|i| (0.5 + 0.5 * (std::f32::consts::TAU * at(i)).cos()).powi(3)).collect();
        let hues = (0..STEPS).map(|i| hsv(at(i), 0.85, 1.0)).collect();
        (bands, hues)
    });
    let step = |v: f32| (v.rem_euclid(1.0) * STEPS as f32) as usize % STEPS;
    let s = (x + 0.6 * y) / 28.0 - t / 50.0;
    let (band, rainbow) = (bands[step(s)], hues[step(s * 0.37 + t / 300.0)]);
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

/// A ring's profile, in game pixels from the line it follows (a thing's outside for `Around`, its edge either side
/// for `Edge`): gold to `solid`, fading out by `solid + FADE`; then a dark rim (its contrast on light ground, sand
/// or a bright floor) from `solid + RIM_IN` to `solid + RIM_OUT`, fading out by `solid + RIM_END`.
const SOLID: f32 = 1.5;
const EDGE_SOLID: f32 = 0.8;
const FADE: f32 = 0.5;
const RIM_IN: f32 = 0.35;
const RIM_OUT: f32 = 0.9;
const RIM_END: f32 = 1.3;
/// The dark rim's colour and its opacity at most.
const RIM: [u8; 3] = [20, 14, 28];
const RIM_ALPHA: f32 = 0.75;

/// Game pixels a mark's ring reaches past it, at most.
fn reach() -> i32 {
    (SOLID + RIM_END).ceil() as i32 + 1
}

/// Gold's and the rim's opacity at distance `d` from a ring's line whose gold runs to `solid`.
fn ring(d: f32, solid: f32) -> (f32, f32) {
    let fade = |d: f32, from: f32, to: f32| ((to - d) / (to - from)).clamp(0.0, 1.0);
    let gold = if d <= solid { 1.0 } else { fade(d, solid, solid + FADE) };
    let rim = if d < solid + RIM_IN {
        0.0
    } else if d <= solid + RIM_OUT {
        RIM_ALPHA
    } else {
        RIM_ALPHA * fade(d, solid + RIM_OUT, solid + RIM_END)
    };
    (gold, rim)
}

/// The distance (in grid cells) from each cell of a `w` x `h` grid to the nearest cell where `inside` holds (0
/// there): a two-pass chamfer transform (steps 1 and the diagonal's square root of 2).
fn distances(w: usize, h: usize, inside: impl Fn(usize) -> bool) -> Vec<f32> {
    const D: f32 = std::f32::consts::SQRT_2;
    let mut d: Vec<f32> = (0..w * h).map(|i| if inside(i) { 0.0 } else { f32::INFINITY }).collect();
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

/// One mark's gold and rim opacity (0-255) over its grid: the mark and the reach of its ring, `detail` cells a game
/// pixel, from game pixel (`m.x - reach`, `m.y - reach`).
fn opacities(m: &Mark, detail: usize) -> (usize, usize, Vec<[u8; 2]>) {
    let margin = reach();
    let (gw, gh) = ((m.w + 2 * margin as usize) * detail, (m.h + 2 * margin as usize) * detail);
    let df = detail as f32;
    // The mask on the grid, once: `detail` cells a mask pixel, offset by the margin (an arrow: its shape, at the
    // cell's centre).
    let inside: Vec<bool> = (0..gw * gh)
        .map(|i| match m.style {
            Style::Arrow(dir) => {
                let at = |c: usize| (c as f32 + 0.5) / df - margin as f32;
                in_arrow(dir, m.w as f32, m.h as f32, at(i % gw), at(i / gw))
            }
            _ => {
                let (mx, my) = (((i % gw) / detail) as i32 - margin, ((i / gw) / detail) as i32 - margin);
                let on = mx >= 0 && my >= 0 && (mx as usize) < m.w && (my as usize) < m.h;
                on && m.mask[my as usize * m.w + mx as usize]
            }
        })
        .collect();
    let byte = |(gold, rim): (f32, f32)| [(gold * 255.0).round() as u8, (rim * 255.0).round() as u8];
    let cells = match m.style {
        Style::Fill => inside.iter().map(|&inn| if inn { [255, 0] } else { [0, 0] }).collect(),
        Style::Around => {
            let out = distances(gw, gh, |i| inside[i]);
            (0..gw * gh).map(|i| if inside[i] { [0, 0] } else { byte(ring(out[i] / df, SOLID)) }).collect()
        }
        Style::Edge => {
            let (out, into) = (distances(gw, gh, |i| inside[i]), distances(gw, gh, |i| !inside[i]));
            (0..gw * gh)
                .map(|i| byte(ring(if inside[i] { into[i] } else { out[i] } / df, EDGE_SOLID)))
                .collect()
        }
        // Solid gold, its edge softened and the dark rim outside it.
        Style::Arrow(_) => {
            let out = distances(gw, gh, |i| inside[i]);
            (0..gw * gh).map(|i| if inside[i] { [255, 0] } else { byte(ring(out[i] / df, 0.0)) }).collect()
        }
    };
    (gw, gh, cells)
}

/// How deep the brick row past a doorway is; how far in from the screen's edge an exit's arrow reaches (its stem to
/// the door frame's top line, short of the doorway's opening: the owner, Nov 29, "bring it up 5 pixels" from the
/// opening's black line 16 in); in a cellar, to the top of the ladder. In game pixels.
const BRICKS: f32 = 8.0;
const TO_DOORWAY: i32 = 11;
const TO_LADDER: usize = 16;

/// Whether the point (`x`, `y`), game pixels from the top-left of a `w` x `h` box, is in the arrow that box holds
/// pointing to side `dir` (direction index 0 E, 1 W, 2 S, 3 N): its head in the outer [`BRICKS`] of the box (from 45%
/// of the way across them to half a pixel short of the far edge), as wide as the box allows up to 14; its shaft, 40%
/// as wide, from the near edge (the door frame's line) to the head.
fn in_arrow(dir: usize, w: f32, h: f32, x: f32, y: f32) -> bool {
    // `u` along the arrow (0 at the near edge, `depth` at the far one), `v` across it from its middle.
    let (u, v, depth, width) = match dir {
        0 => (x, y - h / 2.0, w, h),
        1 => (w - x, y - h / 2.0, w, h),
        2 => (y, x - w / 2.0, h, w),
        _ => (h - y, x - w / 2.0, h, w),
    };
    let tip = depth - 0.5;
    let base = depth - BRICKS * 0.55;
    let head = (width / 2.0 - 1.0).min(7.0);
    let shaft = head * 0.4;
    let along = (0.0..=base).contains(&u) && v.abs() <= shaft;
    along || (base..=tip).contains(&u) && v.abs() <= head * (tip - u) / (tip - base)
}

/// Where an exit's arrow goes (`before`: the RAM the frame started from): at the middle of side `dir`, from the
/// screen's edge in [`TO_DOORWAY`], its head on the brick row Link walks through past the doorway (the tile row
/// outside the door's face, `door_face`: N at tile column 14, row 1); the same place on the overworld and a cave's S
/// opening; 32 pixels along the side. In a cellar 16 wide, from the top down to the top of the ladder that leads to
/// `next`.
fn exit_mark(prg: &[u8], before: &[u8; 0x800], dir: usize, next: Option<u8>) -> Option<Mark> {
    const D: i32 = TO_DOORWAY;
    let (x, y, w, h) = if before[GAME_MODE] == CELLAR_MODE {
        let ladder = zelda::graphics::levels::cellar_ladder_x(prg, before[CUR_LEVEL], before[ROOM_ID], next)?;
        (i32::from(ladder), PLAY_TOP, 16, TO_LADDER)
    } else {
        match dir {
            0 => (SCREEN_W as i32 - D, PLAY_TOP + 72, D as usize, 32),
            1 => (0, PLAY_TOP + 72, D as usize, 32),
            2 => (112, SCREEN_H as i32 - D, 32, D as usize),
            _ => (112, PLAY_TOP, 32, D as usize),
        }
    };
    Some(Mark { style: Style::Arrow(dir), x, y, w, h, mask: vec![true; w * h] })
}

/// `marks` drawn at frame `t`, `detail` image pixels a game pixel: the image of the box they reach and its
/// top-left in those pixels; None when there are none.
pub fn paint(marks: &[Mark], t: u64, detail: u32) -> Option<(Image, i32, i32)> {
    let margin = reach();
    let x0 = (marks.iter().map(|m| m.x).min()? - margin).max(0);
    let y0 = (marks.iter().map(|m| m.y).min()? - margin).max(0);
    let x1 = (marks.iter().map(|m| m.x + m.w as i32).max()? + margin).min(SCREEN_W as i32);
    let y1 = (marks.iter().map(|m| m.y + m.h as i32).max()? + margin).min(SCREEN_H as i32);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let d = detail as usize;
    let (iw, ih) = ((x1 - x0) as usize * d, (y1 - y0) as usize * d);
    // Gold's opacity in R, the rim's in G, the strongest of every mark; coloured after.
    let mut image = Image::new(iw as u32, ih as u32);
    for m in marks {
        let (gw, gh, cells) = opacities(m, d);
        let (ox, oy) = ((m.x - margin - x0) * d as i32, (m.y - margin - y0) * d as i32);
        for gy in 0..gh {
            let iy = oy + gy as i32;
            if !(0..ih as i32).contains(&iy) {
                continue;
            }
            for gx in 0..gw {
                let ix = ox + gx as i32;
                if !(0..iw as i32).contains(&ix) {
                    continue;
                }
                let [gold, rim] = cells[gy * gw + gx];
                let i = (iy as usize * iw + ix as usize) * 4;
                image.rgba[i] = image.rgba[i].max(gold);
                image.rgba[i + 1] = image.rgba[i + 1].max(rim);
            }
        }
    }
    let (tf, df) = (t as f32, detail as f32);
    for (i, px) in image.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (gold, rim) = (f32::from(px[0]) / 255.0, f32::from(px[1]) / 255.0);
        if gold <= 0.0 && rim <= 0.0 {
            continue;
        }
        let c = rainbow_gold((i % iw) as f32 / df + x0 as f32, (i / iw) as f32 / df + y0 as f32, tf);
        // Gold over the rim.
        let alpha = gold + rim * (1.0 - gold);
        let mix = |k: usize| ((c[k] * gold + f32::from(RIM[k]) * rim * (1.0 - gold)) / alpha).round() as u8;
        *px = [mix(0), mix(1), mix(2), (alpha * 255.0).round() as u8];
    }
    Some((image, x0 * detail as i32, y0 * detail as i32))
}

/// The highlights of a replay, a live render: what its render's frame `t` was after, lit, `detail` times finer than
/// the game, over the area the replay draws in (as played the screen, an overlay the world: there over its play area,
/// the lights' rows above the play area cut off). Frame `t` is the replay render's frame `t`.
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
    /// `replay` must find its marks ([`ReplayRender::highlighting`]); `detail` 1 to [`MAX_DETAIL`].
    pub fn new(replay: Arc<ReplayRender>, detail: u32) -> anyhow::Result<Highlights> {
        anyhow::ensure!(replay.highlights(), "the replay was not opened to find what it was after");
        anyhow::ensure!((1..=MAX_DETAIL).contains(&detail), "detail {detail} is not 1 to {MAX_DETAIL}");
        Ok(Highlights { replay, detail, last: Mutex::new(None) })
    }

    fn frame(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        let mut last = self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((at, frame)) = last.as_ref()
            && *at == t
        {
            return Ok(frame.clone());
        }
        let marks = self.replay.marks(t)?;
        let frame = match paint(&marks, t, self.detail) {
            None => None,
            Some((image, x, y)) if self.replay.mode() == ReplayMode::AsPlayed => {
                Some(LiveFrame { image: Arc::new(image), x, y })
            }
            Some((image, x, y)) => match Live::place(&*self.replay, t)? {
                Some((px, py, _, _)) => over_play_area(image, (x, y), (px, py), self.detail),
                None => None,
            },
        };
        *last = Some((t, frame.clone()));
        Ok(frame)
    }
}

/// Lights painted over the screen (`image` at `at`, `detail` times finer) moved over a play area drawn at `play` (its
/// top-left, in the area's own pixels), cut to start at the play area's top: None when nothing is left.
fn over_play_area(image: Image, at: (i32, i32), play: (i32, i32), detail: u32) -> Option<LiveFrame> {
    let d = detail as i32;
    let top = PLAY_TOP * d;
    let cut = (top - at.1).max(0) as u32;
    if cut >= image.height {
        return None;
    }
    let row = image.width as usize * 4;
    let rgba = image.rgba[cut as usize * row..].to_vec();
    let rest = Image { width: image.width, height: image.height - cut, rgba };
    Some(LiveFrame { image: Arc::new(rest), x: play.0 * d + at.0, y: play.1 * d + at.1 + cut as i32 - top })
}

impl Live for Highlights {
    fn size(&self) -> (u32, u32) {
        match self.replay.mode() {
            ReplayMode::AsPlayed => (SCREEN_W as u32, SCREEN_H as u32),
            ReplayMode::Overlay => Live::size(&*self.replay),
        }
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
    use zelda::screen::Underground;

    #[test]
    fn a_ring_goes_round_a_thing_and_leaves_it_alone() {
        let mark = Mark::of(Style::Around, &[(100, 100), (101, 100), (100, 101), (101, 101)]).unwrap();
        let (image, x, y) = paint(&[mark], 0, 4).unwrap();
        let at = |gx: f32, gy: f32| {
            let (ix, iy) = (((gx * 4.0) as i32 - x) as u32, ((gy * 4.0) as i32 - y) as u32);
            image.pixel(ix, iy)
        };
        assert_eq!(at(100.5, 100.5)[3], 0, "the thing itself is left alone");
        assert_eq!(at(99.5, 100.5)[3], 255, "a pixel to its left is gold");
        assert_eq!(at(102.5, 100.5)[3], 255, "half a pixel to its right too");
        let rim = at(102.0 + SOLID + 0.6, 100.5);
        assert!(rim[3] > 0 && rim[0] < 80 && rim[1] < 80, "then a dark rim: {rim:?}");
        assert_eq!(image.width, (2 + 2 * reach() as u32) * 4, "the box reaches past the rim each side");
        assert_eq!(at(102.0 + SOLID + RIM_END + 0.3, 100.5)[3], 0, "nothing past the rim");
    }

    #[test]
    fn an_arrow_points_out_of_its_side() {
        // A 32 x 16 box pointing N: the tip at the top's middle, the head in the top 8 (the bricks), the shaft down to
        // the bottom (the doorway's line), the corners empty.
        let n = |x: f32, y: f32| in_arrow(3, 32.0, 16.0, x, y);
        assert!(n(16.0, 1.0) && n(16.0, 15.9), "the tip, and the shaft's end on the line");
        assert!(n(12.0, 3.0), "the head is wide");
        assert!(!n(16.0, 0.2) && !n(12.0, 9.0), "nothing past the tip; the shaft is narrow");
        assert!(![(1.0, 1.0), (31.0, 1.0), (1.0, 15.0), (31.0, 15.0)].iter().any(|&(x, y)| n(x, y)));
        // The same box pointing S is the N one upside down; a 16 x 32 one pointing E the N one turned.
        for (x, y) in [(16.0, 1.0), (16.0, 15.0), (12.0, 3.0), (12.0, 9.0), (3.0, 2.0)] {
            assert_eq!(in_arrow(2, 32.0, 16.0, x, 16.0 - y), n(x, y));
            assert_eq!(in_arrow(0, 16.0, 32.0, 16.0 - y, x), n(x, y));
        }
    }

    #[test]
    fn an_edge_ring_and_a_fill() {
        let pixels: Vec<(i32, i32)> = (100..110).flat_map(|x| (100..110).map(move |y| (x, y))).collect();
        let (edge, x, y) = paint(&[Mark::of(Style::Edge, &pixels).unwrap()], 0, 2).unwrap();
        let at = |image: &Image, gx: f32, gy: f32| {
            image.pixel(((gx * 2.0) as i32 - x) as u32, ((gy * 2.0) as i32 - y) as u32)[3]
        };
        assert_eq!(at(&edge, 100.2, 105.0), 255, "gold on the edge");
        assert_eq!(at(&edge, 105.0, 105.0), 0, "the middle left alone");
        let (fill, _, _) = paint(&[Mark::of(Style::Fill, &pixels).unwrap()], 0, 2).unwrap();
        assert_eq!(at(&fill, 105.0, 105.0), 255, "a fill covers it all");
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

    #[test]
    fn play_is_lit_in_rooms_caves_and_cellars_but_not_over_the_submenu() {
        assert!(lights(&Screen::Play(None)));
        assert!(lights(&Screen::Play(Some(Hold::Flute))));
        assert!(lights(&Screen::Inside(Underground::Cave, None)));
        assert!(lights(&Screen::Inside(Underground::Cellar, Some(Hold::Paused))));
        assert!(!lights(&Screen::Play(Some(Hold::Submenu))));
        assert!(!lights(&Screen::Inside(Underground::Cave, Some(Hold::Submenu))));
        assert!(!lights(&Screen::LevelLoad));
    }

    #[test]
    fn a_thing_drawn_alone_is_not_its_neighbours() {
        let s = |x: u8, y: u8, tile: u8| Sprite { x, y, tile, attr: 0 };
        let (key, carrier) = (s(100, 120, 0x2A), [s(100, 120, 0x70), s(108, 120, 0x72)]);
        let table = [carrier[0], key, carrier[1], s(140, 120, 0x10)];
        assert_eq!(near(&table, &carrier, 100, 120), vec![key], "the carrier's own sprites left out");
        assert!(near(&table, &[], 100, 160).is_empty(), "another row");
    }

    /// A tile's thing is its own pixels: a sprite over the square is not lit, nothing there is a disc.
    #[test]
    fn a_tile_thing_is_its_own_pixels() {
        const WHITE_INDEX: u8 = 0x30;
        const BLACK: u8 = 0x0F;
        let mut pixels = vec![0x1A_u8; SCREEN_W * SCREEN_H];
        let (col, row) = (10, 5);
        let (x0, y0) = (col * 8, PLAY_TOP + row * 8);
        for (x, y) in square(col, row) {
            pixels[y as usize * SCREEN_W + x as usize] = if (x - x0) % 4 == 0 { BLACK } else { 0x2A };
        }
        let mut covered = vec![false; SCREEN_W * SCREEN_H];
        // A white sprite over the square's corner.
        for (x, y) in (x0..x0 + 4).flat_map(|x| (y0..y0 + 4).map(move |y| (x, y))) {
            pixels[y as usize * SCREEN_W + x as usize] = WHITE_INDEX;
            covered[y as usize * SCREEN_W + x as usize] = true;
        }
        let lit = tile_mark(TileKind::Bright, col, row, 3, &pixels, &covered).unwrap();
        assert_eq!(lit.style, Style::Fill);
        let lit_count = lit.mask.iter().filter(|b| **b).count();
        assert_eq!(lit_count, 256 - 16 - 4 * 16 + 4, "the thing but its black lines and the sprite's corner");
        let ground = vec![0x1A_u8; SCREEN_W * SCREEN_H];
        let spot = tile_mark(TileKind::Bright, col, row, 0, &ground, &vec![false; SCREEN_W * SCREEN_H]).unwrap();
        assert_eq!(spot.style, Style::Edge);
        assert!(spot.mask.iter().filter(|b| **b).count() < 256 * 3 / 4, "a disc, not the square");
    }
}

/// The full run of 2.0.1.2 lit: a fight's monsters ringed, the sword cave's ware, the stairs and a wall to bomb
/// found.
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
        let start = 4600;
        let bytes = std::fs::read(path).unwrap();
        let render = ReplayRender::open(rom, bytes, ReplayMode::AsPlayed, Skips::default(), start)
            .unwrap()
            .highlighting()
            .unwrap();
        let marks = |f: u32| render.marks(u64::from(f - start)).unwrap();
        // The first cave (ox77): TREASURE wood-sword, its ware at X $78 (drawn at $7C) ringed, before it is taken.
        let sword = marks(4640);
        assert!(matches!(&sword[..], [m] if m.style == Style::Around && (0x70..0x80).contains(&m.x)), "{sword:?}");
        // 3x4b, FIGHT: three Zols, each ringed round its own sprites.
        let fight = marks(7400);
        assert_eq!(fight.len(), 3);
        assert!(fight.iter().all(|m| m.style == Style::Around && m.mask.iter().filter(|b| **b).count() > 40));
        // 3x69's stairs: turned gold, not boxed.
        let stairs = marks(10620);
        assert!(matches!(&stairs[..], [m] if m.style == Style::Fill && (m.x, m.y) == (208, 144)), "{stairs:?}");
        // 3x5b's east wall, to bomb: the edge of its hole.
        assert!(marks(12940).iter().any(|m| m.style == Style::Edge && m.x >= 224));
        // ox77, out of the cave, exit W: the arrow at the W edge's middle.
        let west = marks(4950);
        let box_of = |m: &Mark| (m.x, m.y, m.w, m.h);
        assert!(west.iter().any(|m| m.style == Style::Arrow(1) && box_of(m) == (0, 136, 11, 32)), "{west:?}");
        // 3x0f's item cellar, exit N to 3x69: over its one ladder, the left ($30).
        let ladder = marks(11300);
        assert!(ladder.iter().any(|m| m.style == Style::Arrow(3) && (m.x, m.y) == (0x30, 64)), "{ladder:?}");
    }

    /// Lights painted over the screen, moved over an overlay's play area at (512, 352) in the world (detail 2): the
    /// rows above the screen's play area are cut off, the rest lands where its play-area pixels are in the world.
    #[test]
    fn an_overlays_lights_sit_on_its_play_area() {
        let mut image = Image::new(4, 10);
        for (i, px) in image.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *px = [(i / 4) as u8, 0, 0, 255];
        }
        // Screen rows 61.5 to 66.5 (detail 2: 123 to 133); the play area starts at 64 (128): rows 0-4 are cut.
        let lit = over_play_area(image.clone(), (40, 123), (512, 352), 2).unwrap();
        assert_eq!((lit.image.width, lit.image.height), (4, 5));
        assert_eq!(lit.image.pixel(0, 0)[0], 5, "the first row left is the play area's");
        assert_eq!((lit.x, lit.y), (1024 + 40, 704), "at the play area's top in the world");
        // Lights wholly in the play area move whole; wholly above it, none.
        let inside = over_play_area(image.clone(), (0, 200), (512, 352), 2).unwrap();
        assert_eq!((inside.image.height, inside.y), (10, 704 + 72));
        assert!(over_play_area(image, (0, 100), (512, 352), 2).is_none());
    }
}

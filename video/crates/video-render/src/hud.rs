//! A HUD of our own over the game (`video/DESIGN.md` "The HUD"; the owner, Nov 30: "our own nice looking hud up
//! top", the game's own status bar left out with the overlay), a live render of the run a panel follows: at the
//! left, the monsters on screen that can drop something and what each one's kill drops next (`zelda::drops`, the
//! owner's zelda-autosplit drop tracker ported); in the middle the fairy streak (16 kills), the 10th-kill bomb
//! counter and the drop table's cycle; then the items the run picks up, each greyed out until Link has it, the sword
//! the one he holds, the B item boxed in yellow; at the right the rupees, keys and bombs over two rows of hearts.
//!
//! What it shows of each replay frame is read once from the frame's RAM ([`HudState`], [`states`]: one pass over the
//! replay, kept under the replay's assets) and drawn from it; the pictures are the game's own: its items' sprites
//! (`zelda::graphics::sprites::item_sprites`), its heart tiles, its monsters (`crate::enemies`), its letters.

use crate::canvas::{Animation, Live, LiveFrame};
use crate::splits::{fill_rounded, stroke_rounded};
use crate::text::Font;
use crate::{Image, enemies};
use anyhow::Context;
use replay::{Player, Replay};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use zcore::Rom;
use zcore::machine::PALETTE;
use zelda::drops::{self, Counters, DropItem, EnemyDrop, Outcome};
use zelda::graphics::monsters::Monster;
use zelda::graphics::sprites::{item_slot, item_sprites};

/// What a kept state file comes from: this file, the drop prediction, and how a replay is played (`crate::replays`).
static HUD_CODE: LazyLock<String> = LazyLock::new(|| {
    let sources = [include_str!("hud.rs"), drops::SOURCE, include_str!("replays.rs")];
    sha1_smol::Sha1::from(sources.concat()).digest().to_string()
});

/// `GameMode`, `CurLevel`, `RoomId`, `HeartValues`, `HeartPartial`, `InvRupees`, `InvKeys`, `InvBombs`,
/// `InvMaxBombs`, `SelectedItemSlot`, `InvItems` (32 slots from $657: $00 sword ... $1D boomerang, $1E magic
/// boomerang, $1F magic shield), `ObjType`, `ObjX`, `ObjY`.
mod ram {
    pub const GAME_MODE: usize = 0x012;
    pub const CUR_LEVEL: usize = 0x010;
    pub const ROOM_ID: usize = 0x0EB;
    pub const HEARTS: usize = 0x66F;
    pub const PARTIAL: usize = 0x670;
    pub const RUPEES: usize = 0x66D;
    pub const KEYS: usize = 0x66E;
    pub const BOMBS: usize = 0x658;
    pub const MAX_BOMBS: usize = 0x67C;
    pub const SELECTED: usize = 0x656;
    pub const ITEMS: usize = 0x657;
    pub const OBJ_TYPE: usize = 0x34F;
    pub const OBJ_X: usize = 0x070;
    pub const OBJ_Y: usize = 0x084;
}

/// Bytes a [`HudState`] takes in a kept file.
pub const STATE_BYTES: usize = 128;
/// Object slots a state keeps the places of: Link (0), the monsters ($01-$0B) and the rest to $13.
pub const OBJECT_SLOTS: usize = 20;
/// Monsters the drop list shows at most.
pub const DROP_ROWS: usize = 4;

/// What the HUD shows of one frame: the game mode, level and room, the hearts (`HeartValues`, `HeartPartial`),
/// rupees, keys, bombs and the bag's size, the B item's slot, the items (`InvItems`), the drop counters, and up to
/// [`DROP_ROWS`] listed monsters on screen with their next drop; and each object slot's type and place (`ObjType`,
/// `ObjX`, `ObjY`: what the network's attention is drawn to over the game, `crate::network`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct HudState {
    pub mode: u8,
    pub level: u8,
    pub room: u8,
    pub hearts: u8,
    pub partial: u8,
    pub rupees: u8,
    pub keys: u8,
    pub bombs: u8,
    pub max_bombs: u8,
    pub selected: u8,
    pub items: [u8; 32],
    pub counters: Counters,
    pub enemies: [Option<EnemyDrop>; DROP_ROWS],
    /// Each object slot's (type, x, y), slot 0 Link.
    pub objects: [[u8; 3]; OBJECT_SLOTS],
}

impl HudState {
    /// The state of the frame that left `ram`.
    pub fn read(ram: &[u8; 0x800]) -> HudState {
        let view = drops::view(ram);
        let mut enemies = [None; DROP_ROWS];
        for (slot, drop) in enemies.iter_mut().zip(view.enemies) {
            *slot = Some(drop);
        }
        HudState {
            mode: ram[ram::GAME_MODE],
            level: ram[ram::CUR_LEVEL],
            room: ram[ram::ROOM_ID],
            hearts: ram[ram::HEARTS],
            partial: ram[ram::PARTIAL],
            rupees: ram[ram::RUPEES],
            keys: ram[ram::KEYS],
            bombs: ram[ram::BOMBS],
            max_bombs: ram[ram::MAX_BOMBS],
            selected: ram[ram::SELECTED],
            items: ram[ram::ITEMS..ram::ITEMS + 32].try_into().expect("32 bytes"),
            counters: view.counters,
            enemies,
            objects: std::array::from_fn(|s| [ram[ram::OBJ_TYPE + s], ram[ram::OBJ_X + s], ram[ram::OBJ_Y + s]]),
        }
    }

    /// Its bytes in a kept file: the fields in order, then the monsters (type, outcome, item id, the percent or the
    /// bomb-kill flag), then the object slots (type, x, y) from byte 64.
    pub fn to_bytes(&self) -> [u8; STATE_BYTES] {
        let mut b = [0u8; STATE_BYTES];
        b[..10].copy_from_slice(&[
            self.mode,
            self.level,
            self.room,
            self.hearts,
            self.partial,
            self.rupees,
            self.keys,
            self.bombs,
            self.max_bombs,
            self.selected,
        ]);
        b[10..42].copy_from_slice(&self.items);
        let c = &self.counters;
        b[42..46].copy_from_slice(&[c.kill_cycle, c.kill_count, c.help_count, c.help_value]);
        for (i, drop) in self.enemies.iter().enumerate() {
            let Some(d) = drop else { continue };
            let (tag, item, extra) = match d.outcome {
                Outcome::Nothing => (1, 0, 0),
                Outcome::ForcedFairy => (2, DropItem::Fairy.id(), 0),
                Outcome::ForcedHelp { item, bomb_if_bomb_kill } => (3, item.id(), u8::from(bomb_if_bomb_kill)),
                Outcome::Table { item, percent } => (4, item.id(), percent as u8),
            };
            b[46 + 4 * i..50 + 4 * i].copy_from_slice(&[d.kind, tag, item, extra]);
        }
        for (s, object) in self.objects.iter().enumerate() {
            b[64 + 3 * s..67 + 3 * s].copy_from_slice(object);
        }
        b
    }

    pub fn from_bytes(b: &[u8; STATE_BYTES]) -> HudState {
        let mut enemies = [None; DROP_ROWS];
        for (i, slot) in enemies.iter_mut().enumerate() {
            let [kind, tag, item, extra] = b[46 + 4 * i..50 + 4 * i].try_into().expect("4 bytes");
            let item = DropItem::from_id(item).unwrap_or(DropItem::Rupee);
            let outcome = match tag {
                1 => Outcome::Nothing,
                2 => Outcome::ForcedFairy,
                3 => Outcome::ForcedHelp { item, bomb_if_bomb_kill: extra != 0 },
                4 => Outcome::Table { item, percent: u32::from(extra) },
                _ => continue,
            };
            *slot = Some(EnemyDrop { kind, outcome });
        }
        HudState {
            mode: b[0],
            level: b[1],
            room: b[2],
            hearts: b[3],
            partial: b[4],
            rupees: b[5],
            keys: b[6],
            bombs: b[7],
            max_bombs: b[8],
            selected: b[9],
            items: b[10..42].try_into().expect("32 bytes"),
            counters: Counters { kill_cycle: b[42], kill_count: b[43], help_count: b[44], help_value: b[45] },
            enemies,
            objects: std::array::from_fn(|s| b[64 + 3 * s..67 + 3 * s].try_into().expect("3 bytes")),
        }
    }

    /// Each heart, bottom row first then the top, left to right (asm:Text_FormatHeartRows): containers from the high
    /// nibble, the full hearts the low nibble, the next one the partial byte's (empty at 0, half under $80).
    pub fn heart_fills(&self) -> Vec<Heart> {
        let (containers, full) = (usize::from(self.hearts >> 4) + 1, usize::from(self.hearts & 0x0F));
        (0..containers)
            .map(|i| match i.cmp(&full) {
                std::cmp::Ordering::Less => Heart::Full,
                std::cmp::Ordering::Equal if self.partial >= 0x80 => Heart::Full,
                std::cmp::Ordering::Equal if self.partial > 0 => Heart::Half,
                _ => Heart::Empty,
            })
            .collect()
    }
}

/// A heart as the status bar draws it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Heart {
    Full,
    Half,
    Empty,
}

/// The HUD's state of every frame of the replay (the file's `bytes`) to `horizon` (None: its end; `crate::horizon`),
/// kept under `dir` as `<replay SHA-1>/hud-<code>.bin` ([`STATE_BYTES`] a frame; a prefix: `hud-<code>-to<N>.bin`):
/// made the first time, the parts between the replay's recorded states played side by side; read back after, the
/// whole one's or a prefix made at least that far, cut.
pub fn states(rom: Arc<Rom>, bytes: &[u8], dir: &Path, horizon: Option<u32>) -> anyhow::Result<Vec<HudState>> {
    let sha1 = sha1_smol::Sha1::from(bytes).digest().to_string();
    let replay = Replay::parse(bytes.to_vec()).context("read the replay")?;
    let frames = crate::horizon::frames(replay.frames(), horizon);
    let name = dir.join(&sha1).join(format!("hud-{}", &HUD_CODE[..16]));
    if let Some((path, _)) = crate::horizon::find(&name, "bin", frames, replay.frames())
        && let Ok(raw) = std::fs::read(&path)
    {
        let (chunks, rest) = raw.as_chunks::<STATE_BYTES>();
        if rest.is_empty() && chunks.len() >= frames as usize {
            return Ok(chunks[..frames as usize].iter().map(HudState::from_bytes).collect());
        }
    }
    let path = crate::horizon::kept(&name, "bin", frames, replay.frames());
    let parts = crate::horizon::parts(&replay, frames);
    let next = AtomicUsize::new(0);
    let made: Mutex<Vec<(u32, anyhow::Result<Vec<HudState>>)>> = Mutex::new(Vec::new());
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(parts.len());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                while let Some(&(from, to)) = parts.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let read = read_part(Arc::clone(&rom), bytes, from, to);
                    let failed = read.is_err();
                    made.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push((from, read));
                    if failed {
                        next.store(parts.len(), Ordering::Relaxed);
                        return;
                    }
                }
            });
        }
    });
    let mut made = made.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
    made.sort_by_key(|(from, _)| *from);
    let mut out = Vec::with_capacity(frames as usize);
    for (_, read) in made {
        out.extend(read?);
    }
    anyhow::ensure!(out.len() as u32 == frames, "the replay's {frames} frames read {}", out.len());
    std::fs::create_dir_all(path.parent().context("a folder")?)?;
    let tmp = path.with_extension(format!("bin.{}.tmp", std::process::id()));
    std::fs::write(&tmp, out.iter().flat_map(HudState::to_bytes).collect::<Vec<u8>>())?;
    std::fs::rename(&tmp, &path)?;
    Ok(out)
}

/// The states of frames `from..to`, played from the replay's state at `from`, nothing drawn.
fn read_part(rom: Arc<Rom>, bytes: &[u8], from: u32, to: u32) -> anyhow::Result<Vec<HudState>> {
    let replay = Replay::parse(bytes.to_vec()).context("read the replay")?;
    let mut player = Player::open(rom, replay, &|name| {
        Err(std::io::Error::other(format!("the replay starts from state file {name}, which videos do not read")))
    })
    .context("play the replay")?;
    player.seek(from).with_context(|| format!("seek to frame {from}"))?;
    let mut out = Vec::with_capacity((to - from) as usize);
    while player.frame() < to && player.step(false)? {
        out.push(HudState::read(player.nes().ram()));
    }
    Ok(out)
}

// --- drawing ---------------------------------------------------------------------------------------------------------

type Rgba = [u8; 4];

const BACKGROUND: Rgba = [0, 0, 0, 255];
const BOX_TOP: [f32; 3] = [24.0, 32.0, 54.0];
const BOX_BOTTOM: [f32; 3] = [11.0, 15.0, 28.0];
const EDGE: Rgba = [52, 64, 104, 255];
const TITLE: Rgba = [232, 196, 104, 255];
const MUTED: Rgba = [138, 148, 176, 255];
const TEXT: Rgba = [236, 238, 246, 255];
/// The B item's box (the owner: "yellow, not gold like we have for in-game highlighting").
const SELECTED: Rgba = [255, 230, 0, 255];
/// A forced fairy (pink, as the drop tracker shows it).
const FAIRY: Rgba = [255, 120, 200, 255];
const FORCED: Rgba = [96, 170, 255, 255];

/// The design's size: the panel is drawn at this size times `width / DESIGN_W`.
const DESIGN_W: f32 = 1152.0;

/// One place in the item grid: the item slots it shows (the first Link has; the magic boomerang before the wooden
/// one) and the B item slot (`SelectedItemSlot`) that boxes it.
struct Cell {
    slots: &'static [u8],
    select: Option<u8>,
}

/// The item grid's places, in order: the sword, the B items as the submenu orders them, then the rest.
const CELLS: &[Cell] = &[
    Cell { slots: &[0x00], select: None },
    Cell { slots: &[0x1E, 0x1D], select: Some(0) },
    Cell { slots: &[0x01], select: Some(1) },
    Cell { slots: &[0x03], select: None },
    Cell { slots: &[0x02], select: Some(2) },
    Cell { slots: &[0x04], select: Some(4) },
    Cell { slots: &[0x05], select: Some(5) },
    Cell { slots: &[0x06], select: Some(6) },
    Cell { slots: &[0x07], select: Some(7) },
    Cell { slots: &[0x0F], select: Some(0x0F) },
    Cell { slots: &[0x08], select: Some(8) },
    Cell { slots: &[0x09], select: None },
    Cell { slots: &[0x0A], select: None },
    Cell { slots: &[0x0B], select: None },
    Cell { slots: &[0x0C], select: None },
    Cell { slots: &[0x0D], select: None },
    Cell { slots: &[0x0E], select: None },
];

/// Item pictures drawn, by (slot, value, greyed out).
type Icons = Mutex<HashMap<(u8, u8, bool), Arc<Image>>>;
/// Monster pictures, by (type, level, room): None where the game draws none.
type Monsters = Mutex<HashMap<(u8, u8, u8), Option<Arc<Animation>>>>;
/// The last picture drawn and what it was drawn for (the state, the frame when monsters animate).
type Last = Mutex<Option<((HudState, u64), Arc<Image>)>>;

/// The HUD of a run, a live render `width` x `height` (its own pixels, drawn as they are: a panel at scale 1 is one
/// to one with the screen; designed at 1152 x 288, the game's status bar at the 4.5 of a room 1152 wide): frame `t`
/// is the state of replay frame `frames[t]` (past the last, the last).
pub struct Hud {
    prg: Arc<[u8]>,
    states: Arc<Vec<HudState>>,
    frames: Arc<[u32]>,
    width: u32,
    height: u32,
    font: Arc<Font>,
    /// The item grid's places the run fills (any frame it shows has one of their items).
    cells: Vec<usize>,
    hearts: [Image; 3],
    /// What never changes (the boxes, their labels), drawn once; and the B item's box.
    base: Image,
    selected: Image,
    icons: Icons,
    monsters: Monsters,
    last: Last,
}

impl std::fmt::Debug for Hud {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Hud({} x {}, {} frames)", self.width, self.height, self.frames.len())
    }
}

/// The value of an item slot in a state (the bombs' slot holds the count).
fn value(s: &HudState, slot: u8) -> u8 {
    s.items[usize::from(slot & 0x1F)]
}

impl Hud {
    pub fn new(
        prg: Arc<[u8]>,
        states: Arc<Vec<HudState>>,
        frames: Arc<[u32]>,
        size: (u32, u32),
        font: Arc<Font>,
    ) -> Hud {
        let mut owned = [false; 32];
        for &f in frames.iter() {
            if let Some(s) = states.get(f as usize) {
                for (o, &v) in owned.iter_mut().zip(&s.items) {
                    *o |= v != 0;
                }
            }
        }
        let fills = |i: &usize| CELLS[*i].slots.iter().any(|&s| owned[usize::from(s)]);
        let cells = (0..CELLS.len()).filter(|i| *i == 0 || fills(i)).collect();
        let patterns = zelda::graphics::background_patterns(&prg, true);
        // The status bar's hearts are drawn in the overworld's background palette row 1 (red on black).
        let colors = zelda::graphics::palette::background_palette(&prg, 0, true, false)[1];
        let tile = |t: u8| {
            let mut image = Image::new(8, 8);
            for (p, &v) in patterns.0[usize::from(t)].iter().enumerate() {
                if v != 0 {
                    let [r, g, b] = PALETTE[usize::from(colors[usize::from(v)] & 0x3F)];
                    image.rgba[p * 4..p * 4 + 4].copy_from_slice(&[r, g, b, 255]);
                }
            }
            image
        };
        let mut hud = Hud {
            prg,
            states,
            frames,
            width: size.0.max(1),
            height: size.1.max(1),
            font,
            cells,
            hearts: [tile(0xF2), tile(0x65), tile(0x66)],
            base: Image::new(1, 1),
            selected: Image::new(1, 1),
            icons: Mutex::new(HashMap::new()),
            monsters: Mutex::new(HashMap::new()),
            last: Mutex::new(None),
        };
        hud.base = hud.draw_base();
        let k = hud.k();
        let mut selected = Image::new((52.0 * k).ceil() as u32, (60.0 * k).ceil() as u32);
        let rect = (0.0, 0.0, selected.width as f32, selected.height as f32);
        stroke_rounded(&mut selected, rect, 6.0 * k, (3.0 * k).max(1.0), SELECTED);
        hud.selected = selected;
        hud
    }

    /// Its pixels per design pixel ([`DESIGN_W`]).
    fn k(&self) -> f32 {
        self.width as f32 / DESIGN_W
    }

    /// Text at a design `size` and place.
    fn text(&self, image: &mut Image, s: &str, size: f32, x: f32, baseline: f32, color: Rgba) {
        let k = self.k();
        self.font.draw(image, s, (size * k).max(8.0), x * k, baseline * k, color);
    }

    /// The state frame `t` shows.
    fn state(&self, t: u64) -> HudState {
        let shown = usize::try_from(t).ok().and_then(|t| self.frames.get(t)).or(self.frames.last());
        shown.and_then(|&f| self.states.get(f as usize)).copied().unwrap_or_default()
    }

    /// Item slot `slot` worth `value` as the game draws it (`item_sprites`; a flashing item in its second palette, the
    /// orange rupee and the red heart), greyed out with `grey`.
    fn icon(&self, slot: u8, value: u8, grey: bool) -> Option<Arc<Image>> {
        let key = (slot, value, grey);
        if let Some(i) = self.icons.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key) {
            return Some(Arc::clone(i));
        }
        let sprites = item_sprites(&self.prg, slot, value, 8, (0, 0x3F));
        let mut image = enemies::sprites_image(&self.prg, 0, 0x77, &sprites)?;
        if grey {
            for px in image.rgba.as_chunks_mut::<4>().0 {
                let l = (0.3 * f32::from(px[0]) + 0.59 * f32::from(px[1]) + 0.11 * f32::from(px[2])) * 0.6;
                *px = [l as u8, l as u8, l as u8, px[3]];
            }
        }
        let image = Arc::new(image);
        self.icons.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(key, Arc::clone(&image));
        Some(image)
    }

    /// A dropped item's picture.
    fn drop_icon(&self, item: DropItem) -> Option<Arc<Image>> {
        self.icon(item_slot(&self.prg, item.id()), 1, false)
    }

    /// A monster of `kind` as the game draws it in `room` of `level`: standing at a start of its own (`idle_views`: a
    /// Zora surfaced, a Leever up), in the room's palette; for a monster made of parts or with no start of its own,
    /// as a room of the level that spawns it draws it (else another level's).
    fn monster(&self, kind: u8, level: u8, room: u8) -> Option<Arc<Animation>> {
        let mut monsters = self.monsters.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let made = monsters.entry((kind, level, room)).or_insert_with(|| {
            let alone = Monster { slot: 1, kind, x: 0x78, y: 0x8D, dir: 4, visible: true };
            let own = enemies::monster_animations(&self.prg, level, room, &[alone]).into_iter().next();
            own.map(|m| m.animation)
                .or_else(|| {
                    let (l, home) = enemies::home(&self.prg, kind, Some(level))?;
                    enemies::monster(&self.prg, kind, l, home)
                })
                .map(Arc::new)
        });
        made.clone()
    }

    /// What never changes: the black, the boxes with their gradient and edge, their labels.
    fn draw_base(&self) -> Image {
        let k = self.k();
        let mut image = Image::new(self.width, self.height);
        for p in image.rgba.as_chunks_mut::<4>().0 {
            *p = BACKGROUND;
        }
        let mut panel = |(x0, y0, x1, y1): (f32, f32, f32, f32)| {
            let rect = (x0 * k, y0 * k, x1 * k, y1 * k);
            let (top, h) = (rect.1, (rect.3 - rect.1).max(1.0));
            fill_rounded(&mut image, rect, 10.0 * k, |y| {
                let s = ((y - top) / h).clamp(0.0, 1.0);
                let c = |i: usize| (BOX_TOP[i] + (BOX_BOTTOM[i] - BOX_TOP[i]) * s).round() as u8;
                [c(0), c(1), c(2), 255]
            });
            stroke_rounded(&mut image, rect, 10.0 * k, (2.0 * k).max(1.0), EDGE);
        };
        panel((12.0, 12.0, 372.0, 276.0));
        for i in 0..3 {
            let y = 12.0 + 92.0 * i as f32;
            panel((384.0, y, 552.0, y + 80.0));
        }
        panel((564.0, 12.0, 792.0, 276.0));
        panel((804.0, 12.0, 1140.0, 124.0));
        panel((804.0, 136.0, 1140.0, 276.0));
        self.text(&mut image, "DROPS", 16.0, 26.0, 40.0, TITLE);
        for (i, label) in ["FAIRY", "10TH BOMB", "CYCLE"].into_iter().enumerate() {
            self.text(&mut image, label, 16.0, 396.0, 38.0 + 92.0 * i as f32, MUTED);
        }
        self.text(&mut image, "RESOURCES", 16.0, 818.0, 40.0, TITLE);
        self.text(&mut image, "LIFE", 16.0, 818.0, 164.0, TITLE);
        image
    }

    /// The HUD for state `s` at frame `t` (the monsters animate): the base, and what the state shows over it.
    fn draw(&self, s: &HudState, t: u64) -> Image {
        let k = self.k();
        let at = |v: f32| v * k;
        let scale = |n: f32| ((n * k).round() as u32).max(1);
        let mut image = self.base.clone();

        // The drops: each listed monster on screen and its next drop (none on screen: the box empty).
        for (i, d) in s.enemies.iter().flatten().enumerate() {
            let y = 50.0 + 56.0 * i as f32;
            match self.monster(d.kind, s.level, s.room) {
                Some(m) => place(&mut image, &m.at(t).image, (at(22.0), at(y), at(56.0), at(52.0)), scale(3.0)),
                // A monster the game draws no picture of: its name.
                None => {
                    let name = drops::name(d.kind).unwrap_or("?").to_uppercase();
                    let short = name.rsplit(' ').next().unwrap_or(&name).to_owned();
                    self.text(&mut image, &short, 8.0, 22.0, y + 30.0, TEXT);
                }
            }
            let (item, label, color, size) = match d.outcome {
                Outcome::Nothing => (None, "NO DROP".to_owned(), MUTED, 24.0),
                Outcome::ForcedFairy => (Some(DropItem::Fairy), "FAIRY!".to_owned(), FAIRY, 24.0),
                Outcome::ForcedHelp { item, bomb_if_bomb_kill: true } => {
                    (Some(item), "BOMBED: BOMB".to_owned(), FORCED, 16.0)
                }
                Outcome::ForcedHelp { item, .. } => (Some(item), "FORCED".to_owned(), FORCED, 24.0),
                Outcome::Table { item, percent } => (Some(item), format!("{percent}%"), TEXT, 24.0),
            };
            if let Some(icon) = item.and_then(|i| self.drop_icon(i)) {
                place(&mut image, &icon, (at(90.0), at(y), at(40.0), at(52.0)), scale(3.0));
            }
            self.text(&mut image, &label, size, 146.0, y + 36.0, color);
        }

        // The counters: each its count, its icon beside it.
        let c = &s.counters;
        let boxes: [(String, Option<DropItem>, bool); 3] = [
            (format!("{}/16", c.kill_count.min(16)), Some(DropItem::Fairy), c.next_kill_is_fairy()),
            (format!("{}/10", c.help_count.min(10)), Some(DropItem::Bomb), c.next_kill_is_help()),
            (format!("{}", c.kill_cycle % 10), None, false),
        ];
        for (i, (value, icon, hot)) in boxes.into_iter().enumerate() {
            let y = 12.0 + 92.0 * i as f32;
            self.text(&mut image, &value, 24.0, 396.0, y + 66.0, if hot { TITLE } else { TEXT });
            if let Some(icon) = icon.and_then(|i| self.drop_icon(i)) {
                place(&mut image, &icon, (at(506.0), at(y + 34.0), at(36.0), at(40.0)), scale(2.0));
            }
        }

        // The items: the run's, greyed out until Link has one, the B item boxed.
        for (n, &cell) in self.cells.iter().enumerate() {
            let cell = &CELLS[cell];
            let (x, y) = (576.0 + 52.0 * (n % 4) as f32, 22.0 + 64.0 * (n / 4) as f32);
            let has = cell.slots.iter().copied().find(|&slot| value(s, slot) != 0);
            let slot = has.unwrap_or(cell.slots[cell.slots.len() - 1]);
            // The sword's picture is its grade's (a wooden one greyed out before the first).
            let grade = if slot == 0x01 { 1 } else { value(s, slot).max(1) };
            if let Some(icon) = self.icon(slot, grade, has.is_none()) {
                place(&mut image, &icon, (at(x), at(y), at(48.0), at(56.0)), scale(3.0));
            }
            if cell.select == Some(s.selected) && has.is_some() {
                place(&mut image, &self.selected, (at(x - 2.0), at(y - 2.0), at(52.0), at(60.0)), 1);
            }
        }

        // Resources: keys, bombs (one digit each in these runs), rupees (room for three).
        let counts = [(0x17u8, s.keys, 816.0), (0x01, s.bombs, 908.0), (0x16, s.rupees, 1000.0)];
        for (slot, n, x) in counts {
            if let Some(icon) = self.icon(slot, 1, false) {
                place(&mut image, &icon, (at(x), at(52.0), at(24.0), at(52.0)), scale(3.0));
            }
            self.text(&mut image, &format!("X{n}"), 24.0, x + 28.0, 90.0, TEXT);
        }
        // Life: the game's two rows of eight, the first eight below.
        for (i, heart) in s.heart_fills().into_iter().enumerate() {
            let (col, row) = (i % 8, i / 8);
            let (x, y) = (855.0 + 30.0 * col as f32, 228.0 - 32.0 * row as f32);
            let tile = &self.hearts[match heart {
                Heart::Full => 0,
                Heart::Half => 1,
                Heart::Empty => 2,
            }];
            place(&mut image, tile, (at(x), at(y), at(24.0), at(24.0)), scale(3.0));
        }
        image
    }
}

/// Draw `icon` scaled up `scale` times (whole pixels), centred in the box (x, y, w, h).
fn place(image: &mut Image, icon: &Image, (x, y, w, h): (f32, f32, f32, f32), scale: u32) {
    let (iw, ih) = (icon.width * scale, icon.height * scale);
    let (x0, y0) = ((x + (w - iw as f32) / 2.0).round() as i32, (y + (h - ih as f32) / 2.0).round() as i32);
    for sy in 0..ih {
        for sx in 0..iw {
            let p = icon.pixel(sx / scale, sy / scale);
            let (dx, dy) = (x0 + sx as i32, y0 + sy as i32);
            if p[3] == 0 || dx < 0 || dy < 0 || dx >= image.width as i32 || dy >= image.height as i32 {
                continue;
            }
            let i = ((dy as u32 * image.width + dx as u32) * 4) as usize;
            crate::canvas::over(&mut image.rgba[i..i + 4], p);
        }
    }
}

impl Live for Hud {
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn at(&self, t: u64) -> anyhow::Result<Option<LiveFrame>> {
        let s = self.state(t);
        // The same state draws the same picture; with monsters listed, they animate.
        let key = (s, if s.enemies.iter().any(Option::is_some) { t } else { 0 });
        let mut last = self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((k, image)) = last.as_ref()
            && *k == key
        {
            return Ok(Some(LiveFrame { image: Arc::clone(image), x: 0, y: 0 }));
        }
        let image = Arc::new(self.draw(&s, t));
        *last = Some((key, Arc::clone(&image)));
        Ok(Some(LiveFrame { image, x: 0, y: 0 }))
    }

    fn in_order(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_state_reads_back_as_it_was_written() {
        let mut ram = [0u8; 0x800];
        ram[ram::GAME_MODE] = 5;
        (ram[ram::HEARTS], ram[ram::PARTIAL], ram[ram::RUPEES], ram[ram::SELECTED]) = (0x42, 0x70, 255, 1);
        ram[ram::ITEMS] = 2;
        ram[0x34F + 1] = 0x07; // a red Octorok in slot 1
        ram[0x34F + 2] = 0x09; // a blue one
        let s = HudState::read(&ram);
        assert_eq!(s.enemies.iter().flatten().count(), 2);
        assert_eq!(HudState::from_bytes(&s.to_bytes()), s);
    }

    #[test]
    fn hearts_fill_from_the_bottom_row_left_to_right() {
        // 5 containers, 2 full, a partial under $80: two full, a half, two empty.
        let s = HudState { hearts: 0x42, partial: 0x70, ..HudState::default() };
        assert_eq!(s.heart_fills(), [Heart::Full, Heart::Full, Heart::Half, Heart::Empty, Heart::Empty]);
        // Full health: the last heart is the partial one at $FF.
        let full = HudState { hearts: 0x22, partial: 0xFF, ..HudState::default() };
        assert_eq!(full.heart_fills(), [Heart::Full; 3]);
    }
}

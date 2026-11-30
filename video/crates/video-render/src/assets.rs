//! Durable artifacts (`video/DESIGN.md` "Ground rules": cached by content): every render, every room's monster
//! animations and every composed canvas is kept on disk under the assets root (`video/assets/`, gitignored: they
//! are drawn from the ROM) as a PNG and a JSON sidecar, named by the key of its inputs, and read back instead of
//! drawn again.
//!
//! ```text
//! <root>/renders/<name>/<key>.png       the picture (RGBA8, straight alpha)
//! <root>/renders/<name>/<key>.json      what it is: kind, name, key, inputs, size, rooms
//! <root>/enemies/<room name>/<key>.png  every frame of every monster of the room, stacked top to bottom
//! <root>/enemies/<room name>/<key>.json the monsters (slot, type, start), each one's place and frames in the strip
//! <root>/canvases/<name>/<key>.png      a composed canvas (frame 0)
//! <root>/canvases/<name>/<key>.json     its definition (every item, each render or animation by its key)
//! <root>/replays/<replay sha1>/<key>.json  a replay's index (`crate::visits`): its frames' flags, its visits (keyed
//!                                         by the code that reads it, `visits::INDEX_CODE`)
//! ```
//!
//! A render's key hashes [`RENDERER_VERSION`], the PRG image's SHA-1, its name and `lit` (where it matters); a room's
//! enemies' key the same with the room and the spawn configuration; a canvas's hashes its definition. Change what is
//! drawn for the same inputs: bump [`RENDERER_VERSION`].

use crate::canvas::{Animation, AnimationFrame, Canvas, Content, Item};
use crate::enemies::room_enemies;
use crate::visits::{INDEX_CODE, ReplayIndex, index};
use crate::{
    Image, ROOM_H, ROOM_W, Render, RoomPlacement, dungeon_corner, dungeon_origin, dungeons_grid_x, level_rooms,
    room_name, uses_lit,
};
use anyhow::{Context, bail, ensure};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use zcore::Rom;
use zelda::graphics::monsters::{Arrival, Monster, SpawnConfig};

/// The version of what the renders draw: part of every render's key.
pub const RENDERER_VERSION: u32 = 1;

/// The canvases [`Assets::canvas`] knows: each map of rooms, and each map's monsters as a canvas of its own (a layer
/// to put over the map, or not).
pub const CANVAS_NAMES: [&str; 22] = [
    "overworld",
    "dungeons",
    "dungeon1",
    "dungeon2",
    "dungeon3",
    "dungeon4",
    "dungeon5",
    "dungeon6",
    "dungeon7",
    "dungeon8",
    "dungeon9",
    "overworld-enemies",
    "dungeons-enemies",
    "dungeon1-enemies",
    "dungeon2-enemies",
    "dungeon3-enemies",
    "dungeon4-enemies",
    "dungeon5-enemies",
    "dungeon6-enemies",
    "dungeon7-enemies",
    "dungeon8-enemies",
    "dungeon9-enemies",
];

/// The suffix of a map's monsters canvas (`overworld-enemies`).
pub const ENEMIES: &str = "-enemies";

/// One monster of a room, as kept: its animation, its top-left in the room and what it is.
#[derive(Clone, Debug)]
pub struct KeptMonster {
    pub monster: Monster,
    pub x: i32,
    pub y: i32,
    pub animation: Arc<Animation>,
}

/// The assets root over one ROM.
pub struct Assets {
    root: PathBuf,
    prg: Vec<u8>,
    prg_sha1: String,
}

fn sha1_hex(bytes: &[u8]) -> String {
    sha1_smol::Sha1::from(bytes).digest().to_string()
}

fn config_json(config: &SpawnConfig) -> Value {
    let arrival = match config.arrival {
        Arrival::FromNeighbour { dir } => json!({"from_neighbour": dir}),
        Arrival::LevelStart => json!("level_start"),
        Arrival::OutOfCave { walked_out } => json!({"out_of_cave": walked_out}),
        Arrival::OutOfCellar { cellar } => json!({"out_of_cellar": cellar}),
    };
    json!({"arrival": arrival, "spawn_cycle": config.spawn_cycle, "edge_cell": config.edge_cell})
}

impl Assets {
    /// The artifacts under `root` of renders drawn from `prg` (`zcore::Rom::prg`).
    pub fn new(root: impl Into<PathBuf>, prg: &[u8]) -> Assets {
        Assets { root: root.into(), prg: prg.to_vec(), prg_sha1: sha1_hex(prg) }
    }

    pub fn prg(&self) -> &[u8] {
        &self.prg
    }

    /// The key of a render's inputs. `lit` counts only where it changes the render.
    pub fn render_key(&self, name: &str, lit: bool) -> String {
        let inputs = json!({"kind": "render", "version": RENDERER_VERSION, "prg_sha1": self.prg_sha1, "name": name,
                            "lit": lit || !uses_lit(name)});
        sha1_hex(inputs.to_string().as_bytes())
    }

    /// A render, read from its artifact or drawn and kept: (key, render).
    pub fn render(&self, name: &str, lit: bool) -> anyhow::Result<(String, Arc<Render>)> {
        let key = self.render_key(name, lit);
        let base = self.root.join("renders").join(name).join(&key);
        if let Some((render, _)) = load(&base, &key)? {
            return Ok((key, Arc::new(render)));
        }
        let render = crate::render(name, &self.prg, lit)?;
        let sidecar = json!({"kind": "render", "name": name, "key": key, "version": RENDERER_VERSION,
                             "prg_sha1": self.prg_sha1, "lit": lit || !uses_lit(name)});
        save(&base, &render, sidecar)?;
        Ok((key, Arc::new(render)))
    }

    /// A replay's index (`crate::visits`) to `horizon` (None: the whole replay; `crate::horizon`), read from its
    /// artifact (the whole index's, or a prefix's made at least that far, cut) or made (one pass over the replay on
    /// `rom`, which `progress` follows as (frame, frames)) and kept.
    pub fn replay_index(
        &self,
        rom: Arc<Rom>,
        bytes: Vec<u8>,
        horizon: Option<u32>,
        progress: impl FnMut(u32, u32),
    ) -> anyhow::Result<ReplayIndex> {
        let replay_sha1 = sha1_hex(&bytes);
        let key = sha1_hex(
            json!({"kind": "replay-index", "code": INDEX_CODE.as_str(), "prg_sha1": self.prg_sha1,
                   "replay_sha1": replay_sha1})
            .to_string()
            .as_bytes(),
        );
        let frames = replay::Replay::parse(bytes.clone()).context("read the replay")?.frames();
        let upto = crate::horizon::frames(frames, horizon);
        let name = self.root.join("replays").join(&replay_sha1).join(&key);
        if let Some((path, _)) = crate::horizon::find(&name, "json", upto, frames) {
            let kept: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)
                .with_context(|| format!("read {}", path.display()))?;
            ensure!(kept["key"] == key.as_str(), "{}: key {} is not {key}", path.display(), kept["key"]);
            let index = ReplayIndex::from_json(&kept["index"]).with_context(|| format!("read {}", path.display()))?;
            return Ok(index.truncated(upto));
        }
        let made = index(rom, bytes, upto, progress)?;
        let kept = json!({"kind": "replay-index", "key": key, "code": INDEX_CODE.as_str(), "prg_sha1": self.prg_sha1,
                          "replay_sha1": replay_sha1, "frames": upto, "index": made.to_json()});
        let path = crate::horizon::kept(&name, "json", upto, frames);
        std::fs::create_dir_all(path.parent().expect("a folder"))?;
        let tmp = temporary(&path);
        std::fs::write(&tmp, serde_json::to_string(&kept)? + "\n")?;
        std::fs::rename(&tmp, &path)?;
        Ok(made)
    }

    /// The key of a room's enemies.
    pub fn enemies_key(&self, level: u8, room: u8, config: &SpawnConfig) -> String {
        let inputs = json!({"kind": "enemies", "version": RENDERER_VERSION, "prg_sha1": self.prg_sha1,
                            "level": level, "room": room, "spawn": config_json(config)});
        sha1_hex(inputs.to_string().as_bytes())
    }

    /// A room's monsters as animations, read from their artifact or drawn and kept: (key, monsters). An arrival the
    /// level cannot have (out of a cave in a dungeon, out of a cellar on the overworld) is an error.
    pub fn enemies(&self, level: u8, room: u8, config: &SpawnConfig) -> anyhow::Result<(String, Vec<KeptMonster>)> {
        match config.arrival {
            Arrival::OutOfCave { .. } => ensure!(level == 0, "only overworld rooms have caves to come out of"),
            Arrival::OutOfCellar { .. } => ensure!(level > 0, "only dungeon rooms have cellars to come out of"),
            _ => {}
        }
        let key = self.enemies_key(level, room, config);
        let base = self.root.join("enemies").join(room_name(level, room)).join(&key);
        if let Some((strip, sidecar)) = load(&base, &key)? {
            return Ok((key, unstack(&strip.image, &sidecar)?));
        }
        let drawn = room_enemies(&self.prg, level, room, config);
        let width = drawn.iter().map(|m| m.animation.frames[0].render.image.width).max().unwrap_or(1);
        let height: u32 = drawn.iter().flat_map(|m| &m.animation.frames).map(|f| f.render.image.height).sum();
        let mut strip = Image::new(width, height.max(1));
        let mut row = 0u32;
        let mut listed = Vec::new();
        for m in &drawn {
            let (w, h) = (m.animation.frames[0].render.image.width, m.animation.frames[0].render.image.height);
            let mut durations = Vec::new();
            for f in &m.animation.frames {
                for y in 0..h {
                    let src = &f.render.image.rgba[(y * w * 4) as usize..((y + 1) * w * 4) as usize];
                    let at = (((row + y) * width) * 4) as usize;
                    strip.rgba[at..at + src.len()].copy_from_slice(src);
                }
                row += h;
                durations.push(f.duration);
            }
            let mo = &m.monster;
            listed.push(json!({"slot": mo.slot, "kind": mo.kind, "start": [mo.x, mo.y], "dir": mo.dir,
                               "visible": mo.visible, "x": m.x, "y": m.y, "width": w, "height": h,
                               "durations": durations}));
        }
        let sidecar = json!({"kind": "enemies", "key": key, "version": RENDERER_VERSION, "prg_sha1": self.prg_sha1,
                             "level": level, "room": room, "spawn": config_json(config), "monsters": listed});
        let render = Render { image: strip, rooms: Vec::new() };
        save(&base, &render, sidecar.clone())?;
        Ok((key, unstack(&render.image, &sidecar)?))
    }

    /// A room's enemies as a canvas the room's size: one animation a monster, a lower slot drawn over a higher one.
    pub fn enemies_canvas(&self, level: u8, room: u8, config: &SpawnConfig) -> anyhow::Result<Canvas> {
        let (key, monsters) = self.enemies(level, room, config)?;
        let mut canvas = Canvas::new(ROOM_W, ROOM_H);
        for m in monsters {
            let mut item = Item::new(
                format!("slot-{:02x}", m.monster.slot),
                Content::Animation { key: format!("{key}/{}", m.monster.slot), animation: m.animation },
                m.x,
                m.y,
            );
            item.z = -i32::from(m.monster.slot);
            canvas.add(item)?;
        }
        Ok(canvas)
    }

    /// A level's rooms as a canvas of room renders, or (`enemies`) of each room's monsters canvas, `size`; room `r`
    /// at its grid place less `corner` (column, row).
    fn rooms_canvas(&self, level: u8, corner: (u8, u8), size: (u32, u32), enemies: bool, lit: bool, config: &SpawnConfig)
    -> anyhow::Result<Canvas> {
        let mut canvas = Canvas::new(size.0, size.1);
        for room in level_rooms(&self.prg, level)? {
            let name = room_name(level, room);
            let x = (i32::from(room % 16) - i32::from(corner.0)) * ROOM_W as i32;
            let y = (i32::from(room / 16) - i32::from(corner.1)) * ROOM_H as i32;
            if enemies {
                let room_enemies = self.enemies_canvas(level, room, config)?;
                if !room_enemies.items.is_empty() {
                    canvas.add(Item::new(name, Content::Canvas(Arc::new(room_enemies)), x, y))?;
                }
            } else {
                let (key, render) = self.render(&name, lit)?;
                canvas.add(Item::new(name, Content::Render { key, render }, x, y))?;
            }
        }
        Ok(canvas)
    }

    /// A canvas by name ([`CANVAS_NAMES`]):
    /// - `overworld`: 4096 x 1408, the 128 room renders (`room-0-RR`) at their map places;
    /// - `dungeonN`: the bounding box of the level's rooms, its room renders;
    /// - `dungeons`: 8192 x 1408, the nine `dungeonN` canvases at their places in the `dungeons` render (composed, it
    ///   is pixel for pixel that render);
    /// - `<map>-enemies`: the same size, each room's monsters (a canvas named as the room) where the room is, placed
    ///   by `config`; `lit` is unused.
    pub fn canvas(&self, name: &str, lit: bool, config: &SpawnConfig) -> anyhow::Result<Canvas> {
        let (map, enemies) = match name.strip_suffix(ENEMIES) {
            Some(map) => (map, true),
            None => (name, false),
        };
        if map == "overworld" {
            return self.rooms_canvas(0, (0, 0), (16 * ROOM_W, 8 * ROOM_H), enemies, lit, config);
        }
        if let Some(level) = crate::dungeon_level(map) {
            let rooms = level_rooms(&self.prg, level)?;
            let corner = dungeon_corner(&rooms);
            let cols = u32::from(rooms.iter().map(|r| r % 16).max().unwrap_or(0) - corner.0 + 1);
            let rows = u32::from(rooms.iter().map(|r| r / 16).max().unwrap_or(0) - corner.1 + 1);
            return self.rooms_canvas(level, corner, (cols * ROOM_W, rows * ROOM_H), enemies, lit, config);
        }
        match map {
            "dungeons" => {
                let mut canvas = Canvas::new(2 * dungeons_grid_x(7), 8 * ROOM_H);
                for level in 1..=9 {
                    let part = if enemies { format!("dungeon{level}{ENEMIES}") } else { format!("dungeon{level}") };
                    let dungeon = self.canvas(&part, lit, config)?;
                    let (x, y) = dungeon_origin(&self.prg, level)?;
                    canvas.add(Item::new(part, Content::Canvas(Arc::new(dungeon)), x as i32, y as i32))?;
                }
                Ok(canvas)
            }
            _ => bail!("unknown canvas {name}; known: {}", CANVAS_NAMES.join(", ")),
        }
    }

    /// A canvas composed at frame 0, read from its artifact or composed and kept under `name`: (key, render).
    pub fn compose(&self, name: &str, canvas: &Canvas) -> anyhow::Result<(String, Render)> {
        let definition = definition(canvas);
        let key = sha1_hex(definition.to_string().as_bytes());
        let base = self.root.join("canvases").join(name).join(&key);
        if let Some((render, _)) = load(&base, &key)? {
            return Ok((key, render));
        }
        let render = canvas.compose(0)?;
        save(&base, &render, json!({"kind": "canvas", "name": name, "key": key, "definition": definition}))?;
        Ok((key, render))
    }
}

/// A room's monsters back out of their strip and sidecar.
fn unstack(strip: &Image, sidecar: &Value) -> anyhow::Result<Vec<KeptMonster>> {
    let mut out = Vec::new();
    let mut row = 0u32;
    for m in sidecar["monsters"].as_array().context("sidecar monsters")? {
        let n = |k: &str| m[k].as_i64().with_context(|| format!("sidecar monster {k}"));
        let (w, h) = (n("width")? as u32, n("height")? as u32);
        let mut frames = Vec::new();
        for d in m["durations"].as_array().context("sidecar durations")? {
            let mut image = Image::new(w, h);
            for y in 0..h {
                let at = (((row + y) * strip.width) * 4) as usize;
                image.rgba[(y * w * 4) as usize..((y + 1) * w * 4) as usize]
                    .copy_from_slice(&strip.rgba[at..at + (w * 4) as usize]);
            }
            row += h;
            frames.push(AnimationFrame {
                duration: d.as_u64().context("duration")? as u32,
                render: Render { image, rooms: Vec::new() },
            });
        }
        let start = &m["start"];
        let monster = Monster {
            slot: n("slot")? as u8,
            kind: n("kind")? as u8,
            x: start[0].as_u64().context("start x")? as u8,
            y: start[1].as_u64().context("start y")? as u8,
            dir: n("dir")? as u8,
            visible: m["visible"].as_bool().context("visible")?,
        };
        out.push(KeptMonster { monster, x: n("x")? as i32, y: n("y")? as i32, animation: Arc::new(Animation { frames }) });
    }
    Ok(out)
}

/// A canvas as data: every item, a render or animation by its key, a canvas by its own definition.
pub fn definition(canvas: &Canvas) -> Value {
    let items: Vec<Value> = canvas
        .items
        .iter()
        .map(|i| {
            let content = match &i.content {
                Content::Render { key, .. } => json!({"render": key}),
                Content::Animation { key, .. } => json!({"animation": key}),
                Content::Live { key, .. } => json!({"live": key}),
                Content::Canvas(child) => json!({"canvas": definition(child)}),
            };
            json!({"name": i.name, "content": content, "x": i.x, "y": i.y, "scale": i.scale, "z": i.z,
                   "visible": i.visible, "dim": i.dim, "dim_color": i.dim_color, "transparency": i.transparency,
                   "during": i.during, "animation_speed": i.animation_speed})
        })
        .collect();
    json!({"kind": "canvas", "width": canvas.width, "height": canvas.height, "items": items})
}

/// A temporary file beside `path`, unique to this process and call (two writers of one artifact never collide; the
/// last rename wins with a whole file).
fn temporary(path: &Path) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut name = path.file_name().expect("a file").to_os_string();
    name.push(format!(".{}-{n}.tmp", std::process::id()));
    path.with_file_name(name)
}

/// Write `<base>.png` and `<base>.json` (the sidecar plus size and rooms), each through a temporary file.
fn save(base: &Path, render: &Render, mut sidecar: Value) -> anyhow::Result<()> {
    let dir = base.parent().expect("an artifact has a folder");
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let png = base.with_extension("png");
    let tmp = temporary(&png);
    {
        let file = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut encoder = png::Encoder::new(BufWriter::new(file), render.image.width, render.image.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&render.image.rgba)?;
        writer.finish()?;
    }
    std::fs::rename(&tmp, &png)?;
    sidecar["width"] = json!(render.image.width);
    sidecar["height"] = json!(render.image.height);
    sidecar["rooms"] = json!(render.rooms.iter().map(|r| [r.level as u32, r.room as u32, r.x, r.y]).collect::<Vec<_>>());
    let json_path = base.with_extension("json");
    let tmp = temporary(&json_path);
    std::fs::write(&tmp, serde_json::to_string_pretty(&sidecar)? + "\n")?;
    std::fs::rename(&tmp, &json_path)?;
    Ok(())
}

/// Read `<base>.png` and `<base>.json`: the picture and the sidecar; None when either is missing.
fn load(base: &Path, key: &str) -> anyhow::Result<Option<(Render, Value)>> {
    let (png_path, json_path) = (base.with_extension("png"), base.with_extension("json"));
    if !png_path.is_file() || !json_path.is_file() {
        return Ok(None);
    }
    let sidecar: Value = serde_json::from_str(&std::fs::read_to_string(&json_path)?)
        .with_context(|| format!("read {}", json_path.display()))?;
    ensure!(sidecar["key"] == key, "{}: key {} is not {key}", json_path.display(), sidecar["key"]);
    let decoder = png::Decoder::new(BufReader::new(File::open(&png_path)?));
    let mut reader = decoder.read_info().with_context(|| format!("read {}", png_path.display()))?;
    let mut rgba = vec![0; reader.output_buffer_size().context("PNG too large")?];
    let info = reader.next_frame(&mut rgba)?;
    ensure!(
        info.color_type == png::ColorType::Rgba && info.bit_depth == png::BitDepth::Eight,
        "{}: not RGBA8",
        png_path.display()
    );
    rgba.truncate(info.buffer_size());
    let rooms = sidecar["rooms"]
        .as_array()
        .context("sidecar rooms")?
        .iter()
        .map(|r| {
            let n = |i: usize| r[i].as_u64().unwrap_or(0) as u32;
            RoomPlacement { level: n(0) as u8, room: n(1) as u8, x: n(2), y: n(3) }
        })
        .collect();
    Ok(Some((Render { image: Image { width: info.width, height: info.height, rgba }, rooms }, sidecar)))
}

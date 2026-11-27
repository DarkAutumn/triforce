//! Durable artifacts (`video/DESIGN.md` "Ground rules": cached by content): every render and every composed canvas
//! is kept on disk under the assets root (`video/assets/`, gitignored: they are drawn from the ROM) as a PNG and a
//! JSON sidecar, named by the key of its inputs, and read back instead of drawn again.
//!
//! ```text
//! <root>/renders/<name>/<key>.png    the picture (RGBA8, straight alpha)
//! <root>/renders/<name>/<key>.json   what it is: kind, name, key, inputs, size, rooms
//! <root>/canvases/<name>/<key>.png   the composed canvas
//! <root>/canvases/<name>/<key>.json  its definition (every item, each render by its key) and rooms
//! ```
//!
//! A render's key hashes [`RENDERER_VERSION`], the PRG image's SHA-1, its name and `lit` (where it matters); a
//! canvas's hashes its definition. Change what a render draws for the same inputs: bump [`RENDERER_VERSION`].

use crate::canvas::{Canvas, Content, Item};
use crate::{Image, Render, RoomPlacement, dungeon_origin, uses_lit};
use anyhow::{Context, bail, ensure};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The version of what the renders draw: part of every render's key.
pub const RENDERER_VERSION: u32 = 1;

/// The canvases [`Assets::canvas`] knows.
pub const CANVAS_NAMES: [&str; 1] = ["dungeons"];

/// The assets root over one ROM.
pub struct Assets {
    root: PathBuf,
    prg: Vec<u8>,
    prg_sha1: String,
}

fn sha1_hex(bytes: &[u8]) -> String {
    sha1_smol::Sha1::from(bytes).digest().to_string()
}

impl Assets {
    /// The artifacts under `root` of renders drawn from `prg` (`zcore::Rom::prg`).
    pub fn new(root: impl Into<PathBuf>, prg: &[u8]) -> Assets {
        Assets { root: root.into(), prg: prg.to_vec(), prg_sha1: sha1_hex(prg) }
    }

    pub fn root(&self) -> &Path {
        &self.root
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
        if let Some(render) = load(&base, &key)? {
            return Ok((key, Arc::new(render)));
        }
        let render = crate::render(name, &self.prg, lit)?;
        let sidecar = json!({"kind": "render", "name": name, "key": key, "version": RENDERER_VERSION,
                             "prg_sha1": self.prg_sha1, "lit": lit || !uses_lit(name)});
        save(&base, &render, sidecar)?;
        Ok((key, Arc::new(render)))
    }

    /// A canvas by name ([`CANVAS_NAMES`]). `dungeons`: 8192 x 1408, items `dungeon1`-`dungeon9` (the renders) at
    /// their places in the `dungeons` render, z 0: composed as it is, it is pixel for pixel that render.
    pub fn canvas(&self, name: &str, lit: bool) -> anyhow::Result<Canvas> {
        match name {
            "dungeons" => {
                let mut canvas = Canvas::new(8192, 1408);
                for level in 1..=9 {
                    let render_name = format!("dungeon{level}");
                    let (key, render) = self.render(&render_name, lit)?;
                    let (x, y) = dungeon_origin(&self.prg, level)?;
                    canvas.add(Item::new(render_name, Content::Render { key, render }, x as i32, y as i32))?;
                }
                Ok(canvas)
            }
            _ => bail!("unknown canvas {name}; known: {}", CANVAS_NAMES.join(", ")),
        }
    }

    /// A canvas composed, read from its artifact or composed and kept under `name`: (key, render).
    pub fn compose(&self, name: &str, canvas: &Canvas) -> anyhow::Result<(String, Render)> {
        let definition = definition(canvas);
        let key = sha1_hex(definition.to_string().as_bytes());
        let base = self.root.join("canvases").join(name).join(&key);
        if let Some(render) = load(&base, &key)? {
            return Ok((key, render));
        }
        let render = canvas.compose()?;
        save(&base, &render, json!({"kind": "canvas", "name": name, "key": key, "definition": definition}))?;
        Ok((key, render))
    }
}

/// A canvas as data: every item, a render by its key, a canvas by its own definition.
pub fn definition(canvas: &Canvas) -> Value {
    let items: Vec<Value> = canvas
        .items
        .iter()
        .map(|i| {
            let content = match &i.content {
                Content::Render { key, .. } => json!({"render": key}),
                Content::Canvas(child) => json!({"canvas": definition(child)}),
            };
            json!({"name": i.name, "content": content, "x": i.x, "y": i.y, "scale": i.scale, "z": i.z,
                   "dim": i.dim, "dim_color": i.dim_color, "transparency": i.transparency})
        })
        .collect();
    json!({"kind": "canvas", "width": canvas.width, "height": canvas.height, "items": items})
}

/// Write `<base>.png` and `<base>.json` (the sidecar plus size and rooms), each through a temporary file.
fn save(base: &Path, render: &Render, mut sidecar: Value) -> anyhow::Result<()> {
    let dir = base.parent().expect("an artifact has a folder");
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let png = base.with_extension("png");
    let tmp = base.with_extension("png.tmp");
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
    let tmp = base.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&sidecar)? + "\n")?;
    std::fs::rename(&tmp, &json_path)?;
    Ok(())
}

/// Read `<base>.png` and `<base>.json`; None when either is missing.
fn load(base: &Path, key: &str) -> anyhow::Result<Option<Render>> {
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
    Ok(Some(Render { image: Image { width: info.width, height: info.height, rgba }, rooms }))
}

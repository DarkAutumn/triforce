//! `trivideo._video`: the video's renders and canvases for Python (`video/py/trivideo`). Its own module: the video
//! never goes through `triforce._native`. Renders and composed canvases are durable artifacts under the assets root
//! (`$TRIVIDEO_ASSETS`, else the checkout's `video/assets`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use video_render::assets::Assets;
use video_render::canvas as rcanvas;
use video_render::canvas::Live;
use video_render::replays::{ReplayMode, ReplayRender, Skips};
use video_render::screen;
use video_render::stage::{Shot, Stage};
use zelda::graphics::monsters::{Arrival, SpawnConfig};

/// Placement of one room in a render: (level, room, x, y).
type Room = (u8, u8, u32, u32);
/// A render for Python: (width, height, RGBA bytes row-major and not premultiplied, rooms, artifact key).
type PyRender<'py> = (u32, u32, Bound<'py, PyBytes>, Vec<Room>, String);

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn anyhow_err(e: anyhow::Error) -> PyErr {
    PyValueError::new_err(format!("{e:#}"))
}

/// The assets root: `$TRIVIDEO_ASSETS`, else `<checkout>/video/assets`.
fn assets_root() -> PathBuf {
    std::env::var_os("TRIVIDEO_ASSETS")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let checkout = paths::checkout();
            std::fs::canonicalize(&checkout).unwrap_or(checkout).join("video").join("assets")
        })
}

/// The checkout's ROM (`$TRIFORCE_ROM`, the shared store's, `roms/zelda.nes`).
static ROM: LazyLock<Result<Arc<zcore::Rom>, String>> = LazyLock::new(|| {
    let path = paths::rom_path(&paths::checkout())?;
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    zcore::Rom::from_ines(&bytes).map_err(|e| format!("{}: {e}", path.display()))
});

/// The process's assets over the checkout's ROM.
static ASSETS: LazyLock<Result<Assets, String>> =
    LazyLock::new(|| ROM.as_ref().map(|rom| Assets::new(assets_root(), rom.prg())).map_err(Clone::clone));

fn assets() -> PyResult<&'static Assets> {
    ASSETS.as_ref().map_err(err)
}

fn to_py<'py>(py: Python<'py>, key: String, render: &video_render::Render) -> PyRender<'py> {
    let rooms = render.rooms.iter().map(|r| (r.level, r.room, r.x, r.y)).collect();
    (render.image.width, render.image.height, PyBytes::new(py, &render.image.rgba), rooms, key)
}

/// A render by name, read from its artifact or drawn and kept.
#[pyfunction]
#[pyo3(signature = (name, lit=true))]
fn render<'py>(py: Python<'py>, name: &str, lit: bool) -> PyResult<PyRender<'py>> {
    let assets = assets()?;
    let (key, render) = py.detach(|| assets.render(name, lit)).map_err(anyhow_err)?;
    Ok(to_py(py, key, &render))
}

/// The assets root this process keeps artifacts under.
#[pyfunction]
fn assets_dir() -> PathBuf {
    assets_root()
}

/// A canvas: renders, animations and canvases placed with x, y, scale, z, visibility, dim and transparency. Items
/// are named by paths through nested canvases (`dungeon5/enemies`). Change them with `set` or `focus`, draw it with
/// `compose` (frame 0 kept as an artifact under the canvas's name) or make a `stage` for cameras.
#[pyclass(name = "Canvas", module = "trivideo._video")]
struct PyCanvas {
    name: String,
    canvas: rcanvas::Canvas,
}

fn item_dict<'py>(py: Python<'py>, i: &rcanvas::Item) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &i.name)?;
    match &i.content {
        rcanvas::Content::Render { key, .. } => {
            d.set_item("kind", "render")?;
            d.set_item("key", key)?;
        }
        rcanvas::Content::Animation { key, animation } => {
            d.set_item("kind", "animation")?;
            d.set_item("key", key)?;
            d.set_item("period", animation.period())?;
        }
        rcanvas::Content::Live { key, .. } => {
            d.set_item("kind", "live")?;
            d.set_item("key", key)?;
        }
        rcanvas::Content::Canvas(_) => d.set_item("kind", "canvas")?,
    }
    let (w, h) = i.content.size();
    d.set_item("width", w)?;
    d.set_item("height", h)?;
    d.set_item("x", i.x)?;
    d.set_item("y", i.y)?;
    d.set_item("scale", i.scale)?;
    d.set_item("z", i.z)?;
    d.set_item("visible", i.visible)?;
    d.set_item("dim", i.dim)?;
    d.set_item("dim_color", (i.dim_color[0], i.dim_color[1], i.dim_color[2]))?;
    d.set_item("transparency", i.transparency)?;
    d.set_item("during", i.during)?;
    d.set_item("animation_speed", i.animation_speed)?;
    Ok(d)
}

#[pymethods]
impl PyCanvas {
    /// An empty canvas `width` x `height` named `name` (the name its composed frame 0 is kept under).
    #[staticmethod]
    fn empty(name: &str, width: u32, height: u32) -> PyCanvas {
        PyCanvas { name: name.to_owned(), canvas: rcanvas::Canvas::new(width, height) }
    }

    /// Puts `content` on the canvas as item `name` at (x, y), on layer `z`, scaled by the whole number `scale`:
    /// a `Canvas` (as it is now), a `Replay`, or a render's name (drawn `lit`).
    #[pyo3(signature = (name, content, x=0, y=0, z=0, scale=1, lit=true))]
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        py: Python<'_>,
        name: &str,
        content: &Bound<'_, PyAny>,
        x: i32,
        y: i32,
        z: i32,
        scale: u32,
        lit: bool,
    ) -> PyResult<()> {
        let content = if let Ok(canvas) = content.cast::<PyCanvas>() {
            let canvas = canvas.try_borrow().map_err(|_| err("a canvas cannot hold itself"))?;
            rcanvas::Content::Canvas(Arc::new(canvas.canvas.clone()))
        } else if let Ok(replay) = content.cast::<PyReplay>() {
            let replay = replay.get();
            rcanvas::Content::Live { key: replay.render.key.clone(), live: Arc::clone(&replay.render) as Arc<dyn Live> }
        } else if let Ok(render_name) = content.extract::<String>() {
            let assets = assets()?;
            let (key, render) = py.detach(|| assets.render(&render_name, lit)).map_err(anyhow_err)?;
            rcanvas::Content::Render { key, render }
        } else {
            return Err(err("content is a Canvas, a Replay or a render's name"));
        };
        let mut item = rcanvas::Item::new(name, content, x, y);
        item.z = z;
        item.scale = scale;
        self.canvas.add(item).map_err(anyhow_err)
    }

    /// Takes item `name` off the canvas (an error when there is none).
    fn remove(&mut self, name: &str) -> PyResult<()> {
        let before = self.canvas.items.len();
        self.canvas.items.retain(|i| i.name != name);
        if self.canvas.items.len() == before {
            return Err(err(format!("no item {name}")));
        }
        Ok(())
    }

    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    #[getter]
    fn width(&self) -> u32 {
        self.canvas.width
    }

    #[getter]
    fn height(&self) -> u32 {
        self.canvas.height
    }

    /// The items of this canvas, or of the nested canvas at `path`, in the order added, each a dict: name, kind
    /// (render, animation, live or canvas), key (not for a canvas), period (an animation), width, height, x, y,
    /// scale, z, visible, dim, dim_color, transparency, during (the frames it is shown, None: always).
    #[pyo3(signature = (path=None))]
    fn items<'py>(&self, py: Python<'py>, path: Option<&str>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let canvas = match path {
            None => &self.canvas,
            Some(path) => match &self.canvas.item(path).map_err(anyhow_err)?.content {
                rcanvas::Content::Canvas(child) => &**child,
                _ => return Err(err(format!("{path} is not a canvas"))),
            },
        };
        canvas.items.iter().map(|i| item_dict(py, i)).collect()
    }

    /// Change the item at `path`; arguments left out stay as they are. `animation_speed`: how fast the animations in
    /// it run (1 the game's speed, 0.5 half).
    #[pyo3(signature = (path, *, x=None, y=None, scale=None, z=None, visible=None, dim=None, dim_color=None,
                        transparency=None, animation_speed=None))]
    #[allow(clippy::too_many_arguments)]
    fn set(
        &mut self,
        path: &str,
        x: Option<i32>,
        y: Option<i32>,
        scale: Option<u32>,
        z: Option<i32>,
        visible: Option<bool>,
        dim: Option<f32>,
        dim_color: Option<[u8; 3]>,
        transparency: Option<f32>,
        animation_speed: Option<f64>,
    ) -> PyResult<()> {
        let item = self.canvas.item_mut(path).map_err(anyhow_err)?;
        let mut changed = item.clone();
        changed.x = x.unwrap_or(changed.x);
        changed.y = y.unwrap_or(changed.y);
        changed.scale = scale.unwrap_or(changed.scale);
        changed.z = z.unwrap_or(changed.z);
        changed.visible = visible.unwrap_or(changed.visible);
        changed.dim = dim.unwrap_or(changed.dim);
        changed.dim_color = dim_color.unwrap_or(changed.dim_color);
        changed.transparency = transparency.unwrap_or(changed.transparency);
        changed.animation_speed = animation_speed.unwrap_or(changed.animation_speed);
        changed.check().map_err(anyhow_err)?;
        *item = changed;
        Ok(())
    }

    /// Everything but the items at `paths` dimmed by `dim` and `transparency` see-through, at every canvas on the
    /// way to them; those items drawn as they are.
    #[pyo3(signature = (paths, dim=0.0, transparency=0.0))]
    fn focus(&mut self, paths: Vec<String>, dim: f32, transparency: f32) -> PyResult<()> {
        let paths: Vec<&str> = paths.iter().map(String::as_str).collect();
        self.canvas.focus(&paths, dim, transparency).map_err(anyhow_err)
    }

    /// Whether anything visible on the canvas moves.
    #[getter]
    fn animated(&self) -> bool {
        self.canvas.is_animated()
    }

    /// The canvas drawn at frame `t`; frame 0 is read from its artifact or composed and kept.
    #[pyo3(signature = (t=0))]
    fn compose<'py>(&self, py: Python<'py>, t: u64) -> PyResult<PyRender<'py>> {
        if t == 0 {
            let assets = assets()?;
            let (key, render) = py.detach(|| assets.compose(&self.name, &self.canvas)).map_err(anyhow_err)?;
            return Ok(to_py(py, key, &render));
        }
        let render = py.detach(|| self.canvas.compose(t)).map_err(anyhow_err)?;
        Ok(to_py(py, String::new(), &render))
    }

    /// The canvas made ready for cameras (`Stage`), as it is now.
    fn stage(&self, py: Python<'_>) -> PyResult<PyStage> {
        let stage = py.detach(|| Stage::new(&self.canvas)).map_err(anyhow_err)?;
        Ok(PyStage { stage: Arc::new(stage), last: Mutex::new(None) })
    }
}

/// The spawn configuration from Python's arguments.
fn spawn_config(arrival: &str, spawn_cycle: u8, edge_cell: u8) -> PyResult<SpawnConfig> {
    let arrival = match arrival {
        "up" => Arrival::FromNeighbour { dir: 8 },
        "down" => Arrival::FromNeighbour { dir: 4 },
        "left" => Arrival::FromNeighbour { dir: 2 },
        "right" => Arrival::FromNeighbour { dir: 1 },
        "level-start" => Arrival::LevelStart,
        "out-of-cave" => Arrival::OutOfCave { walked_out: false },
        _ => {
            return Err(err(format!(
                "unknown arrival {arrival}; known: up, down, left, right (walking into the room that way), \
                 level-start, out-of-cave"
            )));
        }
    };
    if spawn_cycle > 8 {
        return Err(err(format!("spawn_cycle {spawn_cycle} is not 0-8")));
    }
    Ok(SpawnConfig { arrival, spawn_cycle, edge_cell })
}

/// A canvas by name (`CANVAS_NAMES`), its renders and monster animations read from their artifacts or drawn and
/// kept; the monsters placed as the game places them for Link arriving `arrival` with `SpawnCycle` = `spawn_cycle`
/// and `CurEdgeSpawnCell` = `edge_cell`.
#[pyfunction]
#[pyo3(signature = (name, lit=true, arrival="up", spawn_cycle=0, edge_cell=0x40))]
fn canvas(py: Python<'_>, name: &str, lit: bool, arrival: &str, spawn_cycle: u8, edge_cell: u8) -> PyResult<PyCanvas> {
    let assets = assets()?;
    let config = spawn_config(arrival, spawn_cycle, edge_cell)?;
    let canvas = py.detach(|| assets.canvas(name, lit, &config)).map_err(anyhow_err)?;
    Ok(PyCanvas { name: name.to_owned(), canvas })
}

/// A canvas or a render made ready for cameras: `shoot(x, y, zoom, width, height, t)` is what a camera with the
/// picture point (x, y) at its top-left corner and `zoom` output pixels per picture pixel (any positive number) sees
/// at frame `t`: area-weighted in linear light, transparent outside the picture.
#[pyclass(name = "Stage", module = "trivideo._video", frozen)]
struct PyStage {
    stage: Arc<Stage>,
    /// The last shot: the next one at the same camera only shoots again what moved.
    last: Mutex<Option<Shot>>,
}

#[pymethods]
impl PyStage {
    /// A stage of one picture (RGBA bytes, straight alpha) and its rooms.
    #[staticmethod]
    #[pyo3(signature = (width, height, rgba, rooms=Vec::new()))]
    fn of_image(py: Python<'_>, width: u32, height: u32, rgba: &[u8], rooms: Vec<Room>) -> PyResult<PyStage> {
        if rgba.len() != width as usize * height as usize * 4 {
            return Err(err(format!("{} bytes are not {width} x {height} RGBA", rgba.len())));
        }
        let image = video_render::Image { width, height, rgba: rgba.to_vec() };
        let rooms = rooms
            .into_iter()
            .map(|(level, room, x, y)| video_render::RoomPlacement { level, room, x, y })
            .collect();
        Ok(PyStage { stage: Arc::new(py.detach(|| Stage::of_image(image, rooms))), last: Mutex::new(None) })
    }

    #[getter]
    fn width(&self) -> u32 {
        self.stage.width
    }

    #[getter]
    fn height(&self) -> u32 {
        self.stage.height
    }

    /// The frames after which every animation on the stage has looped together (1 when nothing moves).
    #[getter]
    fn period(&self) -> u64 {
        self.stage.period
    }

    /// Whether a live render (a replay) is on the stage: every frame is drawn when asked, so its period says
    /// nothing of when it repeats.
    #[getter]
    fn live(&self) -> bool {
        self.stage.live
    }

    /// Whether its frames must be asked for in order (a replay played on the emulator is on it).
    #[getter]
    fn in_order(&self) -> bool {
        self.stage.in_order
    }

    #[getter]
    fn rooms(&self) -> Vec<Room> {
        self.stage.rooms.iter().map(|r| (r.level, r.room, r.x, r.y)).collect()
    }

    #[pyo3(signature = (x, y, zoom, width, height, t=0))]
    #[allow(clippy::too_many_arguments)]
    fn shoot<'py>(
        &self,
        py: Python<'py>,
        x: f64,
        y: f64,
        zoom: f64,
        width: u32,
        height: u32,
        t: u64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let camera = video_render::camera::Camera { x, y, zoom, width, height };
        let last = self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        let shot = py.detach(move || self.stage.shoot_after(&camera, t, last)).map_err(anyhow_err)?;
        let bytes = PyBytes::new(py, &shot.image.rgba);
        *self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(shot);
        Ok(bytes)
    }
}

/// The longest a song may take to go round its loop twice (the title's is 160 seconds).
const SONG_LIMIT_FRAMES: u64 = 60 * 60 * 10;

/// The game's song `name` (`SONGS`) captured by its own sound driver alone at `rate`: (mono little-endian f32
/// samples, the sample its loop begins at; None for a song that ends). Going round `samples[loop:]` is the song
/// going on (`zcore::tracks::capture`).
#[pyfunction]
#[pyo3(signature = (name, rate=48_000.0))]
fn song_capture<'py>(py: Python<'py>, name: &str, rate: f64) -> PyResult<(Bound<'py, PyBytes>, Option<usize>)> {
    let Some(&(_, request)) = zcore::tracks::SONGS.iter().find(|(n, _)| *n == name) else {
        let names: Vec<&str> = zcore::tracks::SONGS.iter().map(|(n, _)| *n).collect();
        return Err(err(format!("unknown song {name}; songs: {}", names.join(", "))));
    };
    if !(rate.is_finite() && rate > 0.0) {
        return Err(err(format!("{rate} samples a second")));
    }
    let rom = ROM.as_ref().map_err(err)?.clone();
    let capture = py.detach(|| zcore::tracks::capture(rom, request, rate, SONG_LIMIT_FRAMES));
    let bytes: Vec<u8> = capture.samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    Ok((PyBytes::new(py, &bytes), capture.loop_start.map(|(sample, _)| sample)))
}

/// One camera on the screen: (stage, camera x, camera y, zoom, camera width, camera height, stage frame, screen x,
/// screen y, z).
type PyView = (Py<PyStage>, f64, f64, f64, u32, u32, u64, i32, i32, i32);

/// Frames of the screen (`width` x `height`), each a list of views: RGB bytes a frame, rendered side by side.
#[pyfunction]
fn render_frames<'py>(
    py: Python<'py>,
    width: u32,
    height: u32,
    frames: Vec<Vec<PyView>>,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let frames: Vec<Vec<screen::View>> = frames
        .into_iter()
        .map(|views| {
            views
                .into_iter()
                .map(|(stage, x, y, zoom, cw, ch, t, sx, sy, z)| screen::View {
                    stage: Arc::clone(&stage.get().stage),
                    camera: video_render::camera::Camera { x, y, zoom, width: cw, height: ch },
                    t,
                    x: sx,
                    y: sy,
                    z,
                })
                .collect()
        })
        .collect();
    let frame_bytes = width as usize * height as usize * 3;
    let mut out = vec![0u8; frames.len() * frame_bytes];
    py.detach(|| screen::render(width, height, &frames, &mut out)).map_err(anyhow_err)?;
    if frame_bytes == 0 {
        return Ok(frames.iter().map(|_| PyBytes::new(py, &[])).collect());
    }
    Ok(out.chunks(frame_bytes).map(|chunk| PyBytes::new(py, chunk)).collect())
}

/// One camera on the screen at one frame of a movie: (stage index into a lane, camera x, camera y, zoom, camera
/// width, camera height, stage frame, screen x, screen y, z).
type PyPlaced = (usize, f64, f64, f64, u32, u32, u64, i32, i32, i32);

/// The frames of a movie as `video_render::movie` takes them.
fn placed_frames(frames: Vec<Vec<PyPlaced>>) -> Vec<Vec<video_render::movie::Placed>> {
    frames
        .into_iter()
        .map(|views| {
            views
                .into_iter()
                .map(|(stage, x, y, zoom, cw, ch, t, sx, sy, z)| video_render::movie::Placed {
                    stage,
                    camera: video_render::camera::Camera { x, y, zoom, width: cw, height: ch },
                    t,
                    x: sx,
                    y: sy,
                    z,
                })
                .collect()
        })
        .collect()
}

/// Each lane's stages.
fn lane_stages(lanes: &[Vec<Py<PyStage>>]) -> Vec<Vec<Arc<Stage>>> {
    lanes.iter().map(|lane| lane.iter().map(|s| Arc::clone(&s.get().stage)).collect()).collect()
}

/// `frames` rendered by `lanes` as `render_movie` renders them (`video_render::movie`: a worker a lane, chunks taken
/// in order), each frame's RGB bytes handed back in order: a scene showing a replay played in order drawn side by
/// side (`view.py`). At most `memory` bytes of frames in flight; `progress(done, total)` after every chunk (an error
/// from it stops the render and is raised: a build cancelled, Ctrl-C).
#[pyfunction]
#[pyo3(signature = (width, height, frames, lanes, memory=2 << 30, progress=None))]
fn render_lanes(
    py: Python<'_>,
    width: u32,
    height: u32,
    frames: Vec<Vec<PyPlaced>>,
    lanes: Vec<Vec<Py<PyStage>>>,
    memory: u64,
    progress: Option<Py<PyAny>>,
) -> PyResult<Vec<Py<PyBytes>>> {
    use video_render::movie::{self, CHUNK};
    let lanes = lane_stages(&lanes);
    let frames = placed_frames(frames);
    let chunk_bytes = CHUNK as u64 * u64::from(width) * u64::from(height) * 3;
    let ahead = (memory / chunk_bytes.max(1)).max(lanes.len() as u64) as usize;
    let (total, frame_bytes) = (frames.len(), (width as usize * height as usize * 3).max(1));
    let stopped: Mutex<Option<PyErr>> = Mutex::new(None);
    let mut out: Vec<Py<PyBytes>> = Vec::with_capacity(total);
    let made = py.detach(|| {
        let mut sink = |chunk: &[u8]| -> anyhow::Result<()> {
            Python::attach(|py| -> PyResult<()> {
                out.extend(chunk.chunks(frame_bytes).map(|f| PyBytes::new(py, f).unbind()));
                py.check_signals()?;
                if let Some(p) = &progress {
                    p.call1(py, (out.len(), total))?;
                }
                Ok(())
            })
            .map_err(|e| {
                *stopped.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                anyhow::anyhow!("stopped")
            })
        };
        let mut idle = || {
            Python::attach(|py| py.check_signals()).map_err(|e| {
                *stopped.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                anyhow::anyhow!("stopped")
            })
        };
        movie::render(width, height, &frames, &lanes, ahead, &mut sink, &mut idle)
    });
    if let Some(e) = stopped.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
        return Err(e);
    }
    made.map_err(anyhow_err)?;
    Ok(out)
}

/// The frames written to the movie at `path` as they are rendered (`video_render::movie`): `frames` each the cameras
/// on the screen, naming their stage by its index in a lane; `lanes` the sets of stages the worker threads draw with
/// (one a thread when a stage plays in order); `sound` a file muxed as the movie's AAC track; `encoder` `auto` (NVENC
/// where it works, else x264), `nvenc` or `x264`, at `quality`; at most `memory` bytes of frames in flight;
/// `progress(written, total)` after every chunk written. Ctrl-C stops it (`KeyboardInterrupt`; the part file is
/// removed). The codec used: `h264_nvenc` or `libx264`.
#[pyfunction]
#[pyo3(signature = (path, width, height, frames, lanes, sound=None, encoder="auto", quality=16,
                    memory=16 << 30, progress=None))]
#[allow(clippy::too_many_arguments)]
fn render_movie(
    py: Python<'_>,
    path: PathBuf,
    width: u32,
    height: u32,
    frames: Vec<Vec<PyPlaced>>,
    lanes: Vec<Vec<Py<PyStage>>>,
    sound: Option<PathBuf>,
    encoder: &str,
    quality: u8,
    memory: u64,
    progress: Option<Py<PyAny>>,
) -> PyResult<String> {
    use video_render::movie::{self, CHUNK, Codec, Encoder, Encoding};
    let codec = match encoder {
        "auto" if py.detach(Encoder::nvenc_works) => Codec::Nvenc,
        "auto" | "x264" => Codec::X264,
        "nvenc" => Codec::Nvenc,
        other => return Err(err(format!("encoder {other:?} is not one of auto, nvenc, x264"))),
    };
    let lanes = lane_stages(&lanes);
    let frames = placed_frames(frames);
    let chunk_bytes = CHUNK as u64 * u64::from(width) * u64::from(height) * 3;
    let ahead = (memory / chunk_bytes.max(1)).max(lanes.len() as u64) as usize;
    let (total, frame_bytes) = (frames.len(), width as usize * height as usize * 3);
    // Ctrl-C or a failing progress callback: kept here, the render stopped with a stand-in error.
    let stopped: Mutex<Option<PyErr>> = Mutex::new(None);
    let asked = |written: Option<usize>| -> anyhow::Result<()> {
        let asked = Python::attach(|py| -> PyResult<()> {
            py.check_signals()?;
            if let (Some(p), Some(written)) = (&progress, written) {
                p.call1(py, (written, total))?;
            }
            Ok(())
        });
        asked.map_err(|e| {
            *stopped.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
            anyhow::anyhow!("stopped")
        })
    };
    let made = py.detach(|| -> anyhow::Result<()> {
        let mut encoder = Encoder::start(&path, width, height, sound.as_deref(), Encoding { codec, quality })?;
        let mut written = 0usize;
        let mut sink = |chunk: &[u8]| {
            asked(None)?;
            encoder.write(chunk)?;
            written += chunk.len() / frame_bytes.max(1);
            asked(Some(written))
        };
        movie::render(width, height, &frames, &lanes, ahead, &mut sink, &mut || asked(None))?;
        encoder.finish()
    });
    if let Some(e) = stopped.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
        return Err(e);
    }
    made.map_err(anyhow_err)?;
    Ok(codec.name().to_owned())
}

/// A replay as a live render, for a canvas (`Canvas.add`): played on the emulator frame by frame.
#[pyclass(name = "Replay", module = "trivideo._video", frozen)]
struct PyReplay {
    render: Arc<ReplayRender>,
}

#[pymethods]
impl PyReplay {
    /// What identifies it: the file's SHA-1, the mode with its skips, the start.
    #[getter]
    fn key(&self) -> &str {
        &self.render.key
    }

    /// `as-played` or `overlay`.
    #[getter]
    fn mode(&self) -> &'static str {
        match self.render.mode() {
            ReplayMode::AsPlayed => "as-played",
            ReplayMode::Overlay => "overlay",
        }
    }

    /// Whether menuing is left out of the timeline (always in an overlay).
    #[getter]
    fn skip_menus(&self) -> bool {
        self.render.skips().menus
    }

    /// Whether the room scrolls are left out of the timeline.
    #[getter]
    fn skip_scrolls(&self) -> bool {
        self.render.skips().scrolls
    }

    /// The replay frame the render's frame 0 is.
    #[getter]
    fn start(&self) -> u32 {
        self.render.start()
    }

    /// The replay's input frames.
    #[getter]
    fn replay_frames(&self) -> u32 {
        self.render.replay_frames()
    }

    /// The area it draws in: the screen (256 x 240) as played, the world as an overlay.
    #[getter]
    fn size(&self) -> (u32, u32) {
        self.render.size()
    }

    /// The replay frame render frame `t` shows; None past the replay's end.
    fn replay_frame(&self, py: Python<'_>, t: u64) -> PyResult<Option<u32>> {
        py.detach(|| self.render.replay_frame(t)).map_err(anyhow_err)
    }

    /// The replay frame each of its frames shows, from its first (a planned replay's: from its entry): its
    /// `frame_map` (with frames left out, from the replay's index, made the first time and kept).
    fn frames(&self, py: Python<'_>) -> PyResult<Vec<u32>> {
        Ok(frame_map(py, &self.render)?.frames().to_vec())
    }

    /// Where the picture of render frame `t` is in its area: (x, y, width, height); None when it draws nothing then.
    fn position(&self, py: Python<'_>, t: u64) -> PyResult<Option<(i32, i32, u32, u32)>> {
        let frame = py.detach(|| self.render.at(t)).map_err(anyhow_err)?;
        Ok(frame.map(|f| (f.x, f.y, f.image.width, f.image.height)))
    }

    /// The first frame from `t` on that draws something: `t` as played, the first showing a room in an overlay (a
    /// power-on replay shows none through its title and file select); None when nothing is drawn to the end.
    fn first_drawn(&self, py: Python<'_>, t: u64) -> PyResult<Option<u64>> {
        py.detach(|| self.render.first_drawn(t)).map_err(anyhow_err)
    }

    /// The same replay drawn another way (as `replay` takes them), keeping the places this one has already
    /// played to: it seeks there at once instead of from power on.
    #[pyo3(signature = (mode, skip_menus=false, skip_scrolls=false, start=0))]
    fn reopen(&self, py: Python<'_>, mode: &str, skip_menus: bool, skip_scrolls: bool, start: u32) -> PyResult<PyReplay> {
        let mode = replay_mode(mode)?;
        let skips = Skips { menus: skip_menus, scrolls: skip_scrolls };
        let render = py.detach(|| self.render.reopen(mode, skips, start)).map_err(anyhow_err)?;
        Ok(PyReplay { render: Arc::new(render) })
    }
}

fn replay_mode(mode: &str) -> PyResult<ReplayMode> {
    match mode {
        "as-played" => Ok(ReplayMode::AsPlayed),
        "overlay" => Ok(ReplayMode::Overlay),
        _ => Err(err(format!("unknown replay mode {mode}; known: as-played, overlay"))),
    }
}

/// The META of the replay at `path` as JSON text (the code that played it, its networks).
#[pyfunction]
fn replay_meta(path: PathBuf) -> PyResult<String> {
    let bytes = std::fs::read(&path).map_err(|e| err(format!("{}: {e}", path.display())))?;
    video_render::network::replay_meta(&bytes).map_err(|e| err(format!("{}: {e:#}", path.display())))
}

/// The replay at `path` drawn `mode` (`as-played`: the whole screen; `overlay`: the play area where its room is in
/// the world), from replay frame `start`, leaving out the menuing (`skip_menus`, always in an overlay) and the room
/// scrolls (`skip_scrolls`); `highlights`: finding as it draws what the run was after (`video_render::highlight`),
/// for `highlights`. With `frames`, on that explicit timeline instead, entering at frame `delay`
/// (`ReplayRender::planned`: frame `delay + i` shows replay frame `frames[i]`). `horizon`: the replay frame its passes
/// over the replay (its index, moments, HUD) stop at (`video_render::horizon`; None: the whole replay).
#[pyfunction]
#[pyo3(signature = (path, mode="as-played", skip_menus=false, skip_scrolls=false, start=0, highlights=false,
                    frames=None, delay=0, horizon=None))]
#[allow(clippy::too_many_arguments)]
fn replay(
    py: Python<'_>,
    path: PathBuf,
    mode: &str,
    skip_menus: bool,
    skip_scrolls: bool,
    start: u32,
    highlights: bool,
    frames: Option<Vec<u32>>,
    delay: u64,
    horizon: Option<u32>,
) -> PyResult<PyReplay> {
    let mode = replay_mode(mode)?;
    let rom = Arc::clone(ROM.as_ref().map_err(err)?);
    let bytes = std::fs::read(&path).map_err(|e| err(format!("{}: {e}", path.display())))?;
    let skips = Skips { menus: skip_menus, scrolls: skip_scrolls };
    let render = py
        .detach(|| {
            let render = ReplayRender::open(rom, bytes, mode, skips, start)?.to_horizon(horizon);
            let render = if highlights { render.highlighting()? } else { render };
            match frames {
                Some(frames) => render.planned(frames, delay),
                None => Ok(render),
            }
        })
        .map_err(|e| err(format!("{}: {e:#}", path.display())))?;
    Ok(PyReplay { render: Arc::new(render) })
}

/// The rooms the replay at `path` plays in, in order (`Moments::rooms`): (the replay frame it first shows play
/// there, level, room); a cave or a cellar is not one. To replay frame `horizon` (None: the whole replay;
/// `video_render::horizon`). Read once and kept.
#[pyfunction]
#[pyo3(signature = (path, horizon=None))]
fn room_entries(py: Python<'_>, path: PathBuf, horizon: Option<u32>) -> PyResult<Vec<(u32, u8, u8)>> {
    let bytes = std::fs::read(&path).map_err(|e| err(format!("{}: {e}", path.display())))?;
    Ok(moments(py, bytes, horizon).map_err(|e| err(format!("{}: {e}", path.display())))?.rooms)
}

/// How many frames the replay at `path` has.
#[pyfunction]
fn replay_frames(path: PathBuf) -> PyResult<u32> {
    let bytes = std::fs::read(&path).map_err(|e| err(format!("{}: {e}", path.display())))?;
    video_render::horizon::replay_frames(&bytes).map_err(|e| err(format!("{}: {e:#}", path.display())))
}

/// What `replay` (opened with `highlights`) was after, lit (`video_render::highlight`): a canvas the screen's size
/// (256 x 240) of one live render drawn `detail` times finer, its frame t over the replay's frame t.
#[pyfunction]
#[pyo3(signature = (replay, detail=6))]
fn highlights(replay: &PyReplay, detail: u32) -> PyResult<PyCanvas> {
    let lit = video_render::highlight::Highlights::new(Arc::clone(&replay.render), detail).map_err(anyhow_err)?;
    let (w, h) = lit.size();
    let mut canvas = rcanvas::Canvas::new(w, h);
    let key = format!("highlights/{}/{detail}", replay.render.key);
    canvas.add(rcanvas::Item::new("highlights", rcanvas::Content::Live { key, live: Arc::new(lit) }, 0, 0))
        .map_err(anyhow_err)?;
    Ok(PyCanvas { name: "highlights".into(), canvas })
}

/// A room of an exploded replay: (level, room, frames in its loop).
type RoomFrames = (u8, u8, usize);

/// The replay at `path` exploded (`video_render::explode`): a canvas of `map` (`world`, `overworld`, `dungeons`) with
/// every room the replay plays in there looping its own frames, the menuing left out, the room scrolls kept with
/// `scrolls`, the caves with `caves`, the curtains (a level's, the end of a level's, the ending's) with `curtains`
/// (else their frames left out), the blank screens of going into or out of a cave or cellar with `blank_screens`; a
/// room whose loop is shorter than `hold[0]` frames holds its last frame until it lasts `hold[1]`; its frame 0 is the
/// first frame drawn at or after replay frame `start`. Returns the canvas and the rooms (level, room, frames).
#[pyfunction]
#[pyo3(signature = (path, scrolls=true, caves=true, curtains=true, blank_screens=false, start=0, map="world", hold=None))]
#[allow(clippy::too_many_arguments)]
fn explode(
    py: Python<'_>,
    path: PathBuf,
    scrolls: bool,
    caves: bool,
    curtains: bool,
    blank_screens: bool,
    start: u32,
    map: &str,
    hold: Option<(u32, u32)>,
) -> PyResult<(PyCanvas, Vec<RoomFrames>)> {
    use video_render::explode::{Hold, Keep, Map};
    let rom = Arc::clone(ROM.as_ref().map_err(err)?);
    let bytes = std::fs::read(&path).map_err(|e| err(format!("{}: {e}", path.display())))?;
    let keep = Keep { scrolls, caves, curtains, blank_screens };
    let map = Map::named(map).ok_or_else(|| err(format!("no map {map:?}: world, overworld or dungeons")))?;
    let hold = hold.map(|(under, to)| Hold { under, to });
    let (canvas, rooms) = py
        .detach(|| -> anyhow::Result<_> {
            let dir = assets_root().join("explode");
            let (exploded, key) = video_render::explode::exploded(rom, bytes, keep, Some(&dir))?;
            anyhow::ensure!(exploded.frames() > 0, "it draws no room");
            let canvas = exploded.canvas(&key, exploded.kept_from(start), map, hold)?;
            Ok((canvas, exploded.rooms()))
        })
        .map_err(|e| err(format!("{}: {e:#}", path.display())))?;
    let name = path.file_stem().map_or_else(|| "explode".into(), |s| s.to_string_lossy().into_owned());
    Ok((PyCanvas { name: format!("explode-{name}"), canvas }, rooms))
}

/// How far the replay being exploded has got: (replay frame, frames).
#[pyfunction]
fn explode_progress() -> (u32, u32) {
    video_render::explode::progress()
}

/// The replay frame each frame of `render` shows (`ReplayRender::frame_map`; with frames left out, from the replay's
/// index, made the first time and kept), with the GIL released.
fn frame_map(py: Python<'_>, render: &ReplayRender) -> PyResult<video_render::visits::Timeline> {
    let assets = assets()?;
    py.detach(|| {
        let _one = INDEX_MAKING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        render.frame_map(assets, |f, n| INDEX_PROGRESS.store(u64::from(f) << 32 | u64::from(n), Ordering::Relaxed))
    })
    .map_err(anyhow_err)
}

/// The replay frames a panel of `render` shows, one a frame: `frames` when given (a camera's, switching runs), else
/// the render's own (`frame_map`); and what names them in a picture's key.
fn panel_frames(py: Python<'_>, render: &ReplayRender, frames: Option<Vec<u32>>) -> PyResult<(Arc<[u32]>, String)> {
    Ok(match frames {
        Some(frames) => {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::hash::DefaultHasher::new();
            frames.hash(&mut hasher);
            let digest = hasher.finish();
            (frames.into(), format!("{}/frames-{digest:016x}", render.key))
        }
        None => (frame_map(py, render)?.frames().into(), render.key.clone()),
    })
}

/// The controller of `replay` (`video_render::controller`): a canvas of one live render, the pad `width` canvas pixels
/// wide drawn `detail` times finer, its frame t the buttons held on replay frame `frames[t]` (by default the one
/// `replay`'s frame t shows); `danger`: a tray below the pad (`DANGER_ASPECT` of the width tall in all) showing how
/// likely the network saw Link hit moving, attacking and using his item, each way, labelled in `font`
/// (`video_render::network::dangers`).
#[pyfunction]
#[pyo3(signature = (replay, width, detail=1, frames=None, danger=false, font="game"))]
fn controller(
    py: Python<'_>,
    replay: &PyReplay,
    width: u32,
    detail: u32,
    frames: Option<Vec<u32>>,
    danger: bool,
    font: &str,
) -> PyResult<PyCanvas> {
    let (frames, shown) = panel_frames(py, &replay.render, frames)?;
    let mut pad = video_render::controller::Pad::of_replay(replay.render.bytes(), frames, width, detail)
        .map_err(anyhow_err)?;
    if danger {
        let decisions = py.detach(|| video_render::network::dangers(replay.render.bytes())).map_err(anyhow_err)?;
        pad = pad.with_danger(decisions, self::font(font)?);
    }
    let (w, h) = pad.size();
    let mut canvas = rcanvas::Canvas::new(w, h);
    let key = format!("controller/{shown}/{width}/{detail}/{danger}/{font}");
    let content = rcanvas::Content::Live { key, live: Arc::new(pad) };
    canvas.add(rcanvas::Item::new("pad", content, 0, 0)).map_err(anyhow_err)?;
    Ok(PyCanvas { name: format!("controller-{width}"), canvas })
}

/// The captures opened (`video_render::network::Capture`), by path: one is read once however many renders show it.
type Captures = HashMap<PathBuf, Arc<video_render::network::Capture>>;
static CAPTURES: LazyLock<Mutex<Captures>> = LazyLock::new(Default::default);

/// A capture, opened once. The lock is taken with the GIL released: a thread waiting for it while holding the GIL
/// would keep the one opening the file from getting the GIL back.
fn capture(py: Python<'_>, path: PathBuf) -> PyResult<Arc<video_render::network::Capture>> {
    py.detach(|| {
        let mut kept = CAPTURES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(c) = kept.get(&path) {
            return Ok(Arc::clone(c));
        }
        let opened = Arc::new(video_render::network::Capture::open(&path)?);
        kept.insert(path, Arc::clone(&opened));
        Ok(opened)
    })
    .map_err(anyhow_err)
}

/// The HUD's states of `replay`'s run to its horizon (each frame's objects too), read once and kept.
fn hud_states(py: Python<'_>, replay: &PyReplay) -> PyResult<Arc<Vec<video_render::hud::HudState>>> {
    let rom = Arc::clone(ROM.as_ref().map_err(err)?);
    let render = Arc::clone(&replay.render);
    let states = py
        .detach(|| video_render::hud::states(rom, render.bytes(), &assets_root().join("replays"), render.horizon()))
        .map_err(anyhow_err)?;
    Ok(Arc::new(states))
}

/// The network deciding (`video_render::network::Chart`), from the capture at `capture` of `replay`'s run: a canvas of
/// one live render `width` x `height` (designed at 1920 x 1080), its frame t the decision in force at replay frame
/// `frames[t]` (by default the one `replay`'s frame t shows).
#[pyfunction]
#[pyo3(signature = (replay, capture, width, height, frames=None, font="game"))]
fn network_chart(
    py: Python<'_>,
    replay: &PyReplay,
    capture: PathBuf,
    width: u32,
    height: u32,
    frames: Option<Vec<u32>>,
    font: &str,
) -> PyResult<PyCanvas> {
    let (frames, shown) = panel_frames(py, &replay.render, frames)?;
    let opened = self::capture(py, capture.clone())?;
    let states = hud_states(py, replay)?;
    let chart = video_render::network::Chart::new(opened, states, frames, self::font(font)?, (width, height));
    let mut canvas = rcanvas::Canvas::new(width, height);
    let key = format!("network-chart/{shown}/{}/{width}x{height}/{font}", capture.display());
    canvas.add(rcanvas::Item::new("chart", rcanvas::Content::Live { key, live: Arc::new(chart) }, 0, 0))
        .map_err(anyhow_err)?;
    Ok(PyCanvas { name: "network-chart".into(), canvas })
}

/// Link's attention over `replay` drawn as an overlay (`video_render::network::Attention`), from the capture at
/// `capture`: in each of `windows` (`("entities" | "map", from, until)`, replay frames, `until` not included) the
/// entities he attends to or the map's saliency; a canvas the replay's area, drawn `detail` times finer.
#[pyfunction]
#[pyo3(signature = (replay, capture, windows, detail=4))]
fn attention(
    py: Python<'_>,
    replay: &PyReplay,
    capture: PathBuf,
    windows: Vec<(String, u32, u32)>,
    detail: u32,
) -> PyResult<PyCanvas> {
    use video_render::network::{Attention, Show};
    let shown: Vec<(Show, u32, u32)> = windows
        .iter()
        .map(|(what, from, until)| match what.as_str() {
            "entities" => Ok((Show::Entities, *from, *until)),
            "map" => Ok((Show::Map, *from, *until)),
            other => Err(err(format!("attention shows entities or map, not {other:?}"))),
        })
        .collect::<PyResult<_>>()?;
    let opened = self::capture(py, capture.clone())?;
    let states = hud_states(py, replay)?;
    let live = Attention::new(Arc::clone(&replay.render), opened, states, shown, detail);
    let (w, h) = live.size();
    let mut canvas = rcanvas::Canvas::new(w, h);
    let key = format!("attention/{}/{}/{windows:?}/{detail}", replay.render.key, capture.display());
    canvas.add(rcanvas::Item::new("attention", rcanvas::Content::Live { key, live: Arc::new(live) }, 0, 0))
        .map_err(anyhow_err)?;
    Ok(PyCanvas { name: "attention".into(), canvas })
}

/// The flight over a network's weights (`video_render::weights`, the plane `network_weights.py` writes at `path`): a
/// canvas `width` x `height` whose frames from `start` (scene frames) on are the flight, `frames` long: first close
/// enough to read the weights' values, then zooming out over the whole network, with a count of the numbers on the
/// screen, in `font`.
#[pyfunction]
#[pyo3(signature = (path, width, height, frames, start=0, font="game"))]
fn network_flight(
    py: Python<'_>,
    path: PathBuf,
    width: u32,
    height: u32,
    frames: u64,
    start: u64,
    font: &str,
) -> PyResult<PyCanvas> {
    let font = self::font(font)?;
    let flight = py
        .detach(|| {
            let plane = Arc::new(video_render::weights::Plane::open(&path)?);
            anyhow::Ok(video_render::weights::Flight::new(plane, width, height, start, frames, font))
        })
        .map_err(anyhow_err)?;
    let mut canvas = rcanvas::Canvas::new(width.max(1), height.max(1));
    let key = format!("network-flight/{}/{width}x{height}/{start}+{frames}", path.display());
    let content = rcanvas::Content::Live { key, live: Arc::new(flight) };
    canvas.add(rcanvas::Item::new("flight", content, 0, 0)).map_err(anyhow_err)?;
    Ok(PyCanvas { name: "network-flight".into(), canvas })
}

/// The game's sound on `replay`'s frames (`video_render::sound`: frames it leaves out leave their sound out too):
/// 16-bit mono samples at 48 kHz, 800 a frame, as bytes; the parts `music`, `effects` and the low-hearts beep
/// (`heart_beep`, one of the effects) on or off, or with `mixes` one byte a frame of its own (bit 0 the music, 1 the
/// effects, 2 the beep). Made once (one pass over the replay) and kept under the assets.
#[pyfunction]
#[pyo3(signature = (replay, music=true, effects=true, heart_beep=true, mixes=None))]
fn replay_sound<'py>(
    py: Python<'py>,
    replay: &PyReplay,
    music: bool,
    effects: bool,
    heart_beep: bool,
    mixes: Option<Vec<u8>>,
) -> PyResult<Bound<'py, PyBytes>> {
    use zcore::tracks::Mix;
    let frames = frame_map(py, &replay.render)?;
    let mixes: Vec<Mix> = match mixes {
        Some(bits) => bits.iter().map(|b| Mix { music: b & 1 != 0, effects: b & 2 != 0, beep: b & 4 != 0 }).collect(),
        None => vec![Mix { music, effects, beep: heart_beep }],
    };
    let render = Arc::clone(&replay.render);
    let samples = py
        .detach(|| render.sound(&frames, &mixes, &assets_root().join("sound")))
        .map_err(anyhow_err)?;
    Ok(PyBytes::new(py, &samples.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>()))
}

/// The fonts opened, by what named them: a TrueType or OpenType file's path, or `game` (the game's own tiles).
static FONTS: LazyLock<Mutex<HashMap<String, Arc<video_render::text::Font>>>> = LazyLock::new(Default::default);

fn font(spec: &str) -> PyResult<Arc<video_render::text::Font>> {
    let mut fonts = FONTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(f) = fonts.get(spec) {
        return Ok(Arc::clone(f));
    }
    let f = Arc::new(if spec == "game" {
        video_render::text::Font::game(assets()?.prg())
    } else {
        video_render::text::Font::open(std::path::Path::new(spec)).map_err(anyhow_err)?
    });
    fonts.insert(spec.to_owned(), Arc::clone(&f));
    Ok(f)
}

/// One replay's moments read at a time: a second caller waits and reads the kept file.
static MOMENTS_MAKING: Mutex<()> = Mutex::new(());

/// The moments of the replay of `bytes` (`video_render::moments`) to `horizon` (None: the whole replay), read once and
/// kept under the assets.
fn moments(py: Python<'_>, bytes: Vec<u8>, horizon: Option<u32>) -> PyResult<video_render::moments::Moments> {
    let rom = Arc::clone(ROM.as_ref().map_err(err)?);
    py.detach(|| {
        let _one = MOMENTS_MAKING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        video_render::moments::moments(rom, bytes, &assets_root().join("moments"), horizon)
    })
    .map_err(anyhow_err)
}

/// Replay frames a moments' horizon starts at when it grows to find something (a minute of play), doubling.
const FIRST_HORIZON: u32 = 3600;

/// The replay frame the game of the replay at `path` starts on: the first past the title and the file menu, just
/// after Start is pressed on the file to play (a replay from a state already playing: 0). From its moments, read only
/// as far as it takes (a minute of play, doubled until it is found; `video_render::horizon`) and kept.
#[pyfunction]
fn game_started(py: Python<'_>, path: PathBuf) -> PyResult<u32> {
    let bytes = std::fs::read(&path).map_err(|e| err(format!("{}: {e}", path.display())))?;
    let frames =
        video_render::horizon::replay_frames(&bytes).map_err(|e| err(format!("{}: {e:#}", path.display())))?;
    let mut horizon = FIRST_HORIZON;
    loop {
        let read = moments(py, bytes.clone(), Some(horizon))?;
        if read.started.is_some() || horizon >= frames {
            return Ok(read.started.unwrap_or(0));
        }
        horizon = horizon.saturating_mul(2);
    }
}

/// A monster by name as the game draws it in its room (`video_render::enemies::monster`): in `room` of `level` (that
/// room's palette), else the first room the game spawns it in, `level`'s own rooms first.
fn monster_animation(name: &str, level: Option<u8>, room: Option<u8>) -> PyResult<video_render::canvas::Animation> {
    use video_render::enemies;
    let prg = assets()?.prg();
    let kind = enemies::kind_named(name).ok_or_else(|| err(format!("no monster {name:?}")))?;
    let (level, room) = match (level, room) {
        (_, Some(r)) if r >= 0x80 => return Err(err(format!("room {r:#04x}: a level's rooms are 0x00-0x7f"))),
        (Some(l), Some(r)) => (l, r),
        (_, Some(_)) => return Err(err("a monster's room needs its level")),
        (hint, None) => enemies::home(prg, kind, hint).ok_or_else(|| err(format!("{name} spawns in no room")))?,
    };
    enemies::monster(prg, kind, level, room)
        .ok_or_else(|| err(format!("no {name} in level {level} room {room:#04x}")))
}

/// One split: name, level (None: Zelda), the world record's time there (seconds), its boss (a monster's name) or
/// None.
type SplitSpec = (String, Option<u8>, f64, Option<String>);

/// The splits panel of `replay` (`video_render::splits`): a canvas of one live render `width` x `height` canvas pixels
/// drawn `detail` times finer, its frame t the panel at replay frame `frames[t]` (by default the one `replay`'s frame
/// t shows; the run's time: frames left out are counted). Fonts by `font`'s rule: a file's path or `game`.
#[pyfunction]
#[pyo3(signature = (replay, splits, width, height, detail=1, font="game", bold=None, title="", subtitle="",
                    frames=None))]
#[allow(clippy::too_many_arguments)]
fn splits_panel(
    py: Python<'_>,
    replay: &PyReplay,
    splits: Vec<SplitSpec>,
    width: u32,
    height: u32,
    detail: u32,
    font: &str,
    bold: Option<&str>,
    title: &str,
    subtitle: &str,
    frames: Option<Vec<u32>>,
) -> PyResult<PyCanvas> {
    use video_render::splits::{Panel, Split, Style};
    let moments = moments(py, replay.render.bytes().to_vec(), replay.render.horizon())?;
    let (frames, shown) = panel_frames(py, &replay.render, frames)?;
    // What the panel shows, all of it, names the picture (a composed canvas is kept by its items' keys).
    let key = format!("splits/{shown}/{width}x{height}/{detail}/{font}/{bold:?}/{title:?}/{subtitle:?}/{splits:?}");
    let splits = splits
        .into_iter()
        .map(|(name, level, wr, boss)| {
            // The split's level first (Zelda's: Level 9), so its boss is drawn in that level's palette.
            let icon = boss.map(|b| monster_animation(&b, Some(level.unwrap_or(9)), None)).transpose()?;
            Ok(Split { name, level, wr, icon })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let style = Style {
        regular: self::font(font)?,
        bold: self::font(bold.unwrap_or(font))?,
        title: title.to_owned(),
        subtitle: subtitle.to_owned(),
    };
    let panel = Panel::new(splits, &moments, frames, (width, height), detail, style);
    let mut canvas = rcanvas::Canvas::new(width, height);
    canvas.add(rcanvas::Item::new("splits", rcanvas::Content::Live { key, live: Arc::new(panel) }, 0, 0))
        .map_err(anyhow_err)?;
    Ok(PyCanvas { name: "splits".into(), canvas })
}

/// The room names of `replay` (`video_render::names`): `names` by (level, room), a canvas of one live render `width` x
/// `height` canvas pixels drawn `detail` times finer, its frame t the plate at replay frame `frames[t]` (by default
/// the one `replay`'s frame t shows).
#[pyfunction]
#[pyo3(signature = (replay, names, width, height, detail=1, font="game", frames=None))]
#[allow(clippy::too_many_arguments)]
fn room_names(
    py: Python<'_>,
    replay: &PyReplay,
    names: HashMap<(u8, u8), String>,
    width: u32,
    height: u32,
    detail: u32,
    font: &str,
    frames: Option<Vec<u32>>,
) -> PyResult<PyCanvas> {
    let moments = moments(py, replay.render.bytes().to_vec(), replay.render.horizon())?;
    let (frames, shown) = panel_frames(py, &replay.render, frames)?;
    let typeface = self::font(font)?;
    let plate = video_render::names::RoomNames::new(&names, &moments, typeface, frames, (width, height), detail);
    let mut canvas = rcanvas::Canvas::new(width, height);
    let sorted: std::collections::BTreeMap<_, _> = names.iter().collect();
    let key = format!("room-names/{shown}/{width}x{height}/{detail}/{font}/{sorted:?}");
    canvas.add(rcanvas::Item::new("names", rcanvas::Content::Live { key, live: Arc::new(plate) }, 0, 0))
        .map_err(anyhow_err)?;
    Ok(PyCanvas { name: "room-names".into(), canvas })
}

/// The speed a run plays at (`video_render::names::SpeedBadge`): a canvas of one live render `width` x `height`
/// canvas pixels drawn `detail` times finer, its frame t a plate saying `speeds[t]` (`3X >>`) while it is not 1.
#[pyfunction]
#[pyo3(signature = (speeds, width, height, detail=1, font="game"))]
fn speed_badge(speeds: Vec<f32>, width: u32, height: u32, detail: u32, font: &str) -> PyResult<PyCanvas> {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::hash::DefaultHasher::new();
    speeds.iter().map(|s| s.to_bits()).collect::<Vec<u32>>().hash(&mut hasher);
    let key = format!("speed/{:016x}/{width}x{height}/{detail}/{font}", hasher.finish());
    let badge = video_render::names::SpeedBadge::new(&speeds, self::font(font)?, (width, height), detail);
    let mut canvas = rcanvas::Canvas::new(width, height);
    canvas.add(rcanvas::Item::new("speed", rcanvas::Content::Live { key, live: Arc::new(badge) }, 0, 0))
        .map_err(anyhow_err)?;
    Ok(PyCanvas { name: "speed".into(), canvas })
}

/// The HUD of `replay`'s run (`video_render::hud`): a canvas of one live render `width` x `height` (drawn as it is
/// shown at scale 1), its frame t the HUD at replay frame `frames[t]` (by default the one `replay`'s frame t shows).
/// What it shows of each frame is read once from the replay (one pass, the first time) and kept under the assets.
#[pyfunction]
#[pyo3(signature = (replay, width, height, frames=None, font="game"))]
fn hud(
    py: Python<'_>,
    replay: &PyReplay,
    width: u32,
    height: u32,
    frames: Option<Vec<u32>>,
    font: &str,
) -> PyResult<PyCanvas> {
    let (frames, shown) = panel_frames(py, &replay.render, frames)?;
    let states = hud_states(py, replay)?;
    let prg: Arc<[u8]> = assets()?.prg().into();
    let live = video_render::hud::Hud::new(prg, states, frames, (width, height), self::font(font)?);
    let mut canvas = rcanvas::Canvas::new(width, height);
    let key = format!("hud/{shown}/{width}x{height}/{font}");
    canvas.add(rcanvas::Item::new("hud", rcanvas::Content::Live { key, live: Arc::new(live) }, 0, 0))
        .map_err(anyhow_err)?;
    Ok(PyCanvas { name: "hud".into(), canvas })
}

/// A monster by name (`MONSTER_NAMES`) as the game draws it, animating: a canvas of its animation. In `level`'s
/// `room` (its palette and patterns), else the first room the game spawns it in, `level`'s own rooms first.
#[pyfunction]
#[pyo3(signature = (name, level=None, room=None))]
fn monster(name: &str, level: Option<u8>, room: Option<u8>) -> PyResult<PyCanvas> {
    let animation = monster_animation(name, level, room)?;
    let (w, h) = animation.frames.first().map_or((1, 1), |f| (f.render.image.width, f.render.image.height));
    let mut canvas = rcanvas::Canvas::new(w, h);
    let key = format!("monster/{name}/{level:?}/{room:?}");
    let content = rcanvas::Content::Animation { key, animation: Arc::new(animation) };
    canvas.add(rcanvas::Item::new(name, content, 0, 0)).map_err(anyhow_err)?;
    Ok(PyCanvas { name: format!("monster-{name}"), canvas })
}

/// How far the replay index being made has got: (frame, frames); (0, 0) before any.
static INDEX_PROGRESS: AtomicU64 = AtomicU64::new(0);
/// One replay index made at a time: a second caller waits and reads the kept one.
static INDEX_MAKING: Mutex<()> = Mutex::new(());

/// How far the replay index being made (the first time for a replay) has got: (frame, frames).
#[pyfunction]
fn index_progress() -> (u32, u32) {
    let p = INDEX_PROGRESS.load(Ordering::Relaxed);
    ((p >> 32) as u32, p as u32)
}

/// The replay's index from the assets (made the first time and kept), with the GIL released.
fn replay_index(render: &ReplayRender) -> anyhow::Result<video_render::visits::ReplayIndex> {
    let assets = assets().map_err(|e| anyhow::anyhow!("{e}"))?;
    let _one = INDEX_MAKING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    render.replay_index(assets, |f, n| INDEX_PROGRESS.store(u64::from(f) << 32 | u64::from(n), Ordering::Relaxed))
}

/// The monsters `replay` meets (`video_render::visits::enemies_canvas`), a canvas the world's size: each room shows
/// the monsters of its next visit as they spawned in the replay, nothing while it is visited or after its last
/// visit, on `replay`'s own timeline (its start and the frames it leaves out); `clouds` draws each as its spawn
/// cloud. The replay's index is made the first time (one pass over the replay, `index_progress`) and kept.
#[pyfunction]
#[pyo3(signature = (replay, clouds=false))]
fn replay_enemies(py: Python<'_>, replay: &PyReplay, clouds: bool) -> PyResult<PyCanvas> {
    let assets = assets()?;
    let render = Arc::clone(&replay.render);
    let canvas = py
        .detach(|| {
            let index = replay_index(&render)?;
            video_render::visits::enemies_canvas(assets.prg(), render.sha1(), &index, &render.timeline(&index), clouds)
        })
        .map_err(anyhow_err)?;
    Ok(PyCanvas { name: if clouds { "replay-clouds" } else { "replay-enemies" }.to_owned(), canvas })
}

/// A camera's path that keeps Link in the middle of the view (`video_render::visits::follow_path`): `at(t)` is the
/// place to centre on at frame `t` of the replay it was made for, None where its picture draws nothing.
#[pyclass(name = "FollowPath", module = "trivideo._video", frozen)]
struct PyFollowPath {
    path: Vec<Option<(f32, f32)>>,
}

#[pymethods]
impl PyFollowPath {
    fn at(&self, t: u64) -> Option<(f32, f32)> {
        self.path.get(usize::try_from(t).ok()?).copied().flatten()
    }

    fn __len__(&self) -> usize {
        self.path.len()
    }
}

/// The path a camera follows Link along through `replay` (an overlay: in the world), on its own timeline. Uses the
/// replay's index, made the first time.
#[pyfunction]
fn follow_path(py: Python<'_>, replay: &PyReplay) -> PyResult<PyFollowPath> {
    let render = Arc::clone(&replay.render);
    let path = py.detach(|| replay_index(&render).map(|index| render.follow_path(&index))).map_err(anyhow_err)?;
    Ok(PyFollowPath { path })
}

/// The path a camera follows the room along through `replay` (an overlay: the middle of its play area in the world,
/// moving to the next room through a scroll's frames), on its own timeline. Uses the replay's index.
#[pyfunction]
fn room_path(py: Python<'_>, replay: &PyReplay) -> PyResult<PyFollowPath> {
    let render = Arc::clone(&replay.render);
    let path = py.detach(|| replay_index(&render).map(|index| render.room_path(&index))).map_err(anyhow_err)?;
    Ok(PyFollowPath { path })
}

/// The rooms `replay` (an overlay) leaves, each held as it left it (`video_render::held`): a canvas the world's size,
/// on `replay`'s own timeline (its plan's entry and frames). Uses the replay's index; the pictures are rendered once
/// and kept under the assets.
#[pyfunction]
fn held_rooms(py: Python<'_>, replay: &PyReplay) -> PyResult<PyCanvas> {
    let shown = frame_map(py, &replay.render)?;
    let render = Arc::clone(&replay.render);
    let rom = Arc::clone(ROM.as_ref().map_err(err)?);
    let canvas = py
        .detach(|| {
            let index = replay_index(&render)?;
            let dir = assets_root().join("replays");
            video_render::held::canvas(rom, render.bytes(), &index, shown.frames(), render.entry(), &dir)
        })
        .map_err(anyhow_err)?;
    Ok(PyCanvas { name: "held-rooms".to_owned(), canvas })
}

#[pymodule]
mod _video {
    #[pymodule_export]
    use super::{
        PyCanvas, PyFollowPath, PyReplay, PyStage, assets_dir, attention, canvas, controller, follow_path, held_rooms,
        hud, index_progress, game_started, highlights, monster, network_chart, network_flight, render, render_frames,
        render_lanes, render_movie, replay, replay_enemies, replay_frames, replay_meta, replay_sound, room_entries,
        room_names, room_path, song_capture, speed_badge, splits_panel, explode, explode_progress,
    };

    #[pymodule_init]
    fn init(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
        use pyo3::types::PyModuleMethods;
        m.add("RENDER_NAMES", video_render::RENDER_NAMES.to_vec())?;
        m.add("CANVAS_NAMES", video_render::assets::CANVAS_NAMES.to_vec())?;
        m.add("ARRIVALS", vec!["up", "down", "left", "right", "level-start", "out-of-cave"])?;
        m.add("SONGS", zcore::tracks::SONGS.iter().map(|(n, _)| *n).collect::<Vec<_>>())?;
        // The world (`video_render::world`): its size and where the overworld and the dungeons sit in it.
        use video_render::world;
        m.add("WORLD_SIZE", (world::WIDTH, world::HEIGHT))?;
        m.add("WORLD_OVERWORLD", world::OVERWORLD)?;
        m.add("WORLD_DUNGEONS", world::DUNGEONS)?;
        m.add("CONTROLLER_ASPECT", video_render::controller::ASPECT)?;
        m.add("CONTROLLER_DANGER_ASPECT", video_render::controller::DANGER_ASPECT)?;
        m.add("MONSTER_NAMES", video_render::enemies::MONSTER_NAMES.iter().map(|(n, _)| *n).collect::<Vec<_>>())
    }
}

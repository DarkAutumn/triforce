//! `trivideo._video`: the video's renders and canvases for Python (`video/py/trivideo`). Its own module: the video
//! never goes through `triforce._native`. Renders and composed canvases are durable artifacts under the assets root
//! (`$TRIVIDEO_ASSETS`, else the checkout's `video/assets`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};
use video_render::assets::Assets;
use video_render::canvas as rcanvas;
use video_render::scene::{Scene, Shot};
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

/// The process's assets over the checkout's ROM (`$TRIFORCE_ROM`, the shared store's, `roms/zelda.nes`).
static ASSETS: LazyLock<Result<Assets, String>> = LazyLock::new(|| {
    let path = paths::rom_path(&paths::checkout())?;
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let rom = zcore::Rom::from_ines(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Assets::new(assets_root(), rom.prg()))
});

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
/// `compose` (frame 0 kept as an artifact under the canvas's name) or make a `scene` for cameras.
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
    Ok(d)
}

#[pymethods]
impl PyCanvas {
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
    /// (render, animation or canvas), key, width, height, x, y, scale, z, visible, dim, dim_color, transparency.
    #[pyo3(signature = (path=None))]
    fn items<'py>(&mut self, py: Python<'py>, path: Option<&str>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let canvas = match path {
            None => &self.canvas,
            Some(path) => match &self.canvas.item_mut(path).map_err(anyhow_err)?.content {
                rcanvas::Content::Canvas(child) => &**child,
                _ => return Err(err(format!("{path} is not a canvas"))),
            },
        };
        canvas.items.iter().map(|i| item_dict(py, i)).collect()
    }

    /// Change the item at `path`; arguments left out stay as they are.
    #[pyo3(signature = (path, *, x=None, y=None, scale=None, z=None, visible=None, dim=None, dim_color=None,
                        transparency=None))]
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

    /// The canvas made ready for cameras (`Scene`), as it is now.
    fn scene(&self, py: Python<'_>) -> PyResult<PyScene> {
        let scene = py.detach(|| Scene::new(&self.canvas)).map_err(anyhow_err)?;
        Ok(PyScene { scene, last: Mutex::new(None) })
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
#[pyclass(name = "Scene", module = "trivideo._video")]
struct PyScene {
    scene: Scene,
    /// The last shot: the next one at the same camera only shoots again what moved.
    last: Mutex<Option<Shot>>,
}

#[pymethods]
impl PyScene {
    /// A scene of one picture (RGBA bytes, straight alpha) and its rooms.
    #[staticmethod]
    #[pyo3(signature = (width, height, rgba, rooms=Vec::new()))]
    fn of_image(py: Python<'_>, width: u32, height: u32, rgba: &[u8], rooms: Vec<Room>) -> PyResult<PyScene> {
        if rgba.len() != width as usize * height as usize * 4 {
            return Err(err(format!("{} bytes are not {width} x {height} RGBA", rgba.len())));
        }
        let image = video_render::Image { width, height, rgba: rgba.to_vec() };
        let rooms = rooms
            .into_iter()
            .map(|(level, room, x, y)| video_render::RoomPlacement { level, room, x, y })
            .collect();
        Ok(PyScene { scene: py.detach(|| Scene::of_image(image, rooms)), last: Mutex::new(None) })
    }

    #[getter]
    fn width(&self) -> u32 {
        self.scene.width
    }

    #[getter]
    fn height(&self) -> u32 {
        self.scene.height
    }

    /// The frames after which every animation in the scene has looped together (1 when nothing moves).
    #[getter]
    fn period(&self) -> u64 {
        self.scene.period
    }

    #[getter]
    fn rooms(&self) -> Vec<Room> {
        self.scene.rooms.iter().map(|r| (r.level, r.room, r.x, r.y)).collect()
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
        let mut guard = self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let last = guard.take();
        let shot = py.detach(move || self.scene.shoot_after(&camera, t, last)).map_err(anyhow_err)?;
        let bytes = PyBytes::new(py, &shot.image.rgba);
        *guard = Some(shot);
        Ok(bytes)
    }
}

#[pymodule]
mod _video {
    #[pymodule_export]
    use super::{PyCanvas, PyScene, assets_dir, canvas, render};

    #[pymodule_init]
    fn init(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
        use pyo3::types::PyModuleMethods;
        m.add("RENDER_NAMES", video_render::RENDER_NAMES.to_vec())?;
        m.add("CANVAS_NAMES", video_render::assets::CANVAS_NAMES.to_vec())?;
        m.add("ARRIVALS", vec!["up", "down", "left", "right", "level-start", "out-of-cave"])
    }
}

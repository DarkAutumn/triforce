//! `trivideo._video`: the video's renders and canvases for Python (`video/py/trivideo`). Its own module: the video
//! never goes through `triforce._native`. Renders and composed canvases are durable artifacts under the assets root
//! (`$TRIVIDEO_ASSETS`, else the checkout's `video/assets`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::path::PathBuf;
use std::sync::LazyLock;
use video_render::assets::Assets;
use video_render::canvas as rcanvas;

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

/// A canvas: renders placed with x, y, scale, z, dim and transparency. Change items with `set` or `focus`, draw it
/// with `compose` (kept as an artifact under the canvas's name).
#[pyclass(name = "Canvas", module = "trivideo._video")]
struct PyCanvas {
    name: String,
    canvas: rcanvas::Canvas,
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

    /// The items in the order added, each a dict: name, kind (render or canvas), key, x, y, scale, z, dim,
    /// dim_color, transparency.
    fn items<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.canvas
            .items
            .iter()
            .map(|i| {
                let d = PyDict::new(py);
                d.set_item("name", &i.name)?;
                match &i.content {
                    rcanvas::Content::Render { key, .. } => {
                        d.set_item("kind", "render")?;
                        d.set_item("key", key)?;
                    }
                    rcanvas::Content::Canvas(_) => d.set_item("kind", "canvas")?,
                }
                d.set_item("x", i.x)?;
                d.set_item("y", i.y)?;
                d.set_item("scale", i.scale)?;
                d.set_item("z", i.z)?;
                d.set_item("dim", i.dim)?;
                d.set_item("dim_color", (i.dim_color[0], i.dim_color[1], i.dim_color[2]))?;
                d.set_item("transparency", i.transparency)?;
                Ok(d)
            })
            .collect()
    }

    /// Change one item; arguments left out stay as they are.
    #[pyo3(signature = (item, *, x=None, y=None, scale=None, z=None, dim=None, dim_color=None, transparency=None))]
    #[allow(clippy::too_many_arguments)]
    fn set(
        &mut self,
        item: &str,
        x: Option<i32>,
        y: Option<i32>,
        scale: Option<u32>,
        z: Option<i32>,
        dim: Option<f32>,
        dim_color: Option<[u8; 3]>,
        transparency: Option<f32>,
    ) -> PyResult<()> {
        let mut changed = self.canvas.item_mut(item).map_err(anyhow_err)?.clone();
        changed.x = x.unwrap_or(changed.x);
        changed.y = y.unwrap_or(changed.y);
        changed.scale = scale.unwrap_or(changed.scale);
        changed.z = z.unwrap_or(changed.z);
        changed.dim = dim.unwrap_or(changed.dim);
        changed.dim_color = dim_color.unwrap_or(changed.dim_color);
        changed.transparency = transparency.unwrap_or(changed.transparency);
        changed.check().map_err(anyhow_err)?;
        *self.canvas.item_mut(item).map_err(anyhow_err)? = changed;
        Ok(())
    }

    /// Everything but `item` dimmed by `dim` and `transparency` see-through; `item` drawn as it is.
    #[pyo3(signature = (item, dim=0.0, transparency=0.0))]
    fn focus(&mut self, item: &str, dim: f32, transparency: f32) -> PyResult<()> {
        self.canvas.focus(item, dim, transparency).map_err(anyhow_err)
    }

    /// The canvas drawn, read from its artifact or composed and kept.
    fn compose<'py>(&self, py: Python<'py>) -> PyResult<PyRender<'py>> {
        let assets = assets()?;
        let (key, render) = py.detach(|| assets.compose(&self.name, &self.canvas)).map_err(anyhow_err)?;
        Ok(to_py(py, key, &render))
    }
}

/// A canvas by name (`CANVAS_NAMES`), its renders read from their artifacts or drawn and kept.
#[pyfunction]
#[pyo3(signature = (name, lit=true))]
fn canvas(py: Python<'_>, name: &str, lit: bool) -> PyResult<PyCanvas> {
    let assets = assets()?;
    let canvas = py.detach(|| assets.canvas(name, lit)).map_err(anyhow_err)?;
    Ok(PyCanvas { name: name.to_owned(), canvas })
}

/// A picture ready for cameras: it and its successive halvings. `shoot` is what a camera at (x, y) (the picture
/// point at the output's top-left), zoom (output pixels per picture pixel, any positive number) and an output size
/// sees: area-weighted in linear light, transparent outside the picture.
#[pyclass(name = "Pyramid", module = "trivideo._video")]
struct PyPyramid {
    pyramid: video_render::camera::Pyramid,
}

#[pymethods]
impl PyPyramid {
    #[new]
    fn new(py: Python<'_>, width: u32, height: u32, rgba: &[u8]) -> PyResult<PyPyramid> {
        if rgba.len() != width as usize * height as usize * 4 {
            return Err(err(format!("{} bytes are not {width} x {height} RGBA", rgba.len())));
        }
        let image = video_render::Image { width, height, rgba: rgba.to_vec() };
        Ok(PyPyramid { pyramid: py.detach(|| video_render::camera::Pyramid::new(image)) })
    }

    fn shoot<'py>(
        &self,
        py: Python<'py>,
        x: f64,
        y: f64,
        zoom: f64,
        width: u32,
        height: u32,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let camera = video_render::camera::Camera { x, y, zoom, width, height };
        let image = py.detach(|| camera.shoot(&self.pyramid)).map_err(anyhow_err)?;
        Ok(PyBytes::new(py, &image.rgba))
    }
}

#[pymodule]
mod _video {
    #[pymodule_export]
    use super::{PyCanvas, PyPyramid, assets_dir, canvas, render};

    #[pymodule_init]
    fn init(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
        use pyo3::types::PyModuleMethods;
        m.add("RENDER_NAMES", video_render::RENDER_NAMES.to_vec())?;
        m.add("CANVAS_NAMES", video_render::assets::CANVAS_NAMES.to_vec())
    }
}

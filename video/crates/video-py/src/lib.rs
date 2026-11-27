//! `trivideo._video`: the video's renders for Python (`video/py/trivideo`). Its own module: the video never goes
//! through `triforce._native`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Placement of one room in a render: (level, room, x, y).
type Room = (u8, u8, u32, u32);

/// A render by name: (width, height, RGBA bytes row-major and not premultiplied, rooms). The ROM is the checkout's
/// (`$TRIFORCE_ROM`, the shared store's, `roms/zelda.nes`).
#[pyfunction]
#[pyo3(signature = (name, lit=true))]
fn render<'py>(py: Python<'py>, name: &str, lit: bool) -> PyResult<(u32, u32, Bound<'py, PyBytes>, Vec<Room>)> {
    let err = |e: String| PyValueError::new_err(e);
    let path = paths::rom_path(&paths::checkout()).map_err(err)?;
    let bytes = std::fs::read(&path).map_err(|e| err(format!("{}: {e}", path.display())))?;
    let rom = zcore::Rom::from_ines(&bytes).map_err(|e| err(format!("{}: {e}", path.display())))?;
    let render = py.detach(|| video_render::render(name, rom.prg(), lit)).map_err(|e| err(format!("{e:#}")))?;
    let rooms = render.rooms.iter().map(|r| (r.level, r.room, r.x, r.y)).collect();
    Ok((render.image.width, render.image.height, PyBytes::new(py, &render.image.rgba), rooms))
}

#[pymodule]
mod _video {
    #[pymodule_export]
    use super::render;

    #[pymodule_init]
    fn init(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
        use pyo3::types::PyModuleMethods;
        m.add("RENDER_NAMES", video_render::RENDER_NAMES.to_vec())
    }
}

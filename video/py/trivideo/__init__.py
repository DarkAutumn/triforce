"""The triforce video's Python library (video/DESIGN.md). Renders and canvases come from its own Rust module,
trivideo._video; both are durable artifacts under assets_dir() (a PNG and a JSON sidecar each, named by the key of
their inputs), read back instead of drawn again."""

from dataclasses import dataclass
from pathlib import Path

from trivideo import _video
from trivideo._video import CANVAS_NAMES, RENDER_NAMES

__all__ = ["CANVAS_NAMES", "RENDER_NAMES", "Canvas", "Pyramid", "Render", "assets_dir", "canvas", "render"]


@dataclass(frozen=True)
class Render:
    """A picture: straight RGBA8 pixels, row-major, transparent where nothing is drawn; rooms as (level, room, x, y);
    key: its artifact's key."""

    name: str
    width: int
    height: int
    rgba: bytes
    rooms: list[tuple[int, int, int, int]]
    key: str


def render(name: str, lit: bool = True) -> Render:
    """The render `name` (one of RENDER_NAMES); `lit` draws dark dungeon rooms lit. ValueError on an unknown name."""
    width, height, rgba, rooms, key = _video.render(name, lit)
    return Render(name, width, height, rgba, rooms, key)


class Canvas:
    """Renders placed with x, y, scale, z, dim and transparency (each in [0, 1]); `focus` dims and/or fades all but
    one item, `set` changes one, `compose` draws it (and keeps the result)."""

    def __init__(self, inner):
        self._inner = inner

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def width(self) -> int:
        return self._inner.width

    @property
    def height(self) -> int:
        return self._inner.height

    def items(self) -> list[dict]:
        return self._inner.items()

    def set(self, item: str, **changes) -> "Canvas":
        """Change an item: any of x, y, scale, z, dim, dim_color, transparency."""
        self._inner.set(item, **changes)
        return self

    def focus(self, item: str, dim: float = 0.0, transparency: float = 0.0) -> "Canvas":
        """Everything but `item` dimmed toward black by `dim` and `transparency` see-through; `item` as it is."""
        self._inner.focus(item, dim, transparency)
        return self

    def compose(self) -> Render:
        width, height, rgba, rooms, key = self._inner.compose()
        return Render(f"canvas:{self.name}", width, height, rgba, rooms, key)


def canvas(name: str, lit: bool = True) -> Canvas:
    """The canvas `name` (one of CANVAS_NAMES). `dungeons`: the nine dungeon renders at their grid places."""
    return Canvas(_video.canvas(name, lit))


def assets_dir() -> Path:
    """Where renders and composed canvases are kept: $TRIVIDEO_ASSETS, else the checkout's video/assets."""
    return Path(_video.assets_dir())


class Pyramid:
    """A render ready for cameras. `shoot(x, y, zoom, width, height)`: RGBA bytes of what a camera sees with the
    render point (x, y) at its top-left corner, `zoom` output pixels per render pixel (any positive number), each
    output pixel the area-weighted average of the render pixels it covers (linear light; exact nearest-neighbour at a
    whole-number zoom on whole pixels); transparent outside the render."""

    def __init__(self, render: Render):
        self.render = render
        self._inner = _video.Pyramid(render.width, render.height, render.rgba)

    def shoot(self, x: float, y: float, zoom: float, width: int, height: int) -> bytes:
        return self._inner.shoot(x, y, zoom, width, height)

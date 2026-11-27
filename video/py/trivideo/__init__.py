"""The triforce video's Python library (video/DESIGN.md). Renders come from its own Rust module, trivideo._video."""

from dataclasses import dataclass

from trivideo._video import RENDER_NAMES
from trivideo._video import render as _render

__all__ = ["RENDER_NAMES", "Render", "render"]


@dataclass(frozen=True)
class Render:
    """A render: straight RGBA8 pixels, row-major, transparent where nothing is drawn; rooms as (level, room, x, y)."""

    name: str
    width: int
    height: int
    rgba: bytes
    rooms: list[tuple[int, int, int, int]]


def render(name: str, lit: bool = True) -> Render:
    """The render `name` (one of RENDER_NAMES); `lit` draws dark dungeon rooms lit. ValueError on an unknown name."""
    width, height, rgba, rooms = _render(name, lit)
    return Render(name, width, height, rgba, rooms)

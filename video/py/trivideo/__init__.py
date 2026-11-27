"""The triforce video's Python library (video/DESIGN.md). Renders, monster animations and canvases come from its own
Rust module, trivideo._video; each is a durable artifact under assets_dir() (a PNG and a JSON sidecar, named by the
key of its inputs), read back instead of drawn again. A Scene is a render or a canvas made ready for cameras."""

from dataclasses import dataclass
from pathlib import Path

from trivideo import _video
from trivideo._video import ARRIVALS, CANVAS_NAMES, RENDER_NAMES

__all__ = ["ARRIVALS", "CANVAS_NAMES", "RENDER_NAMES", "Canvas", "Render", "Scene", "assets_dir", "canvas", "render"]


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
    """The render `name` (one of RENDER_NAMES, or `room-<level>-<room hex>`); `lit` draws dark dungeon rooms lit.
    ValueError on an unknown name."""
    width, height, rgba, rooms, key = _video.render(name, lit)
    return Render(name, width, height, rgba, rooms, key)


class Scene:
    """A render or a canvas made ready for cameras. `shoot(x, y, zoom, width, height, t=0)`: RGBA bytes of what a
    camera sees at frame `t` with the picture point (x, y) at its top-left corner and `zoom` output pixels per
    picture pixel (any positive number): each output pixel the area-weighted average of the pixels it covers (linear
    light; exact nearest-neighbour at a whole-number zoom on whole pixels), transparent outside. `period`: the frames
    after which everything in it has looped (1 when nothing moves)."""

    def __init__(self, inner):
        self._inner = inner

    @classmethod
    def of_render(cls, render: Render) -> "Scene":
        return cls(_video.Scene.of_image(render.width, render.height, render.rgba, render.rooms))

    @property
    def width(self) -> int:
        return self._inner.width

    @property
    def height(self) -> int:
        return self._inner.height

    @property
    def period(self) -> int:
        return self._inner.period

    @property
    def rooms(self) -> list[tuple[int, int, int, int]]:
        return self._inner.rooms

    def shoot(self, x: float, y: float, zoom: float, width: int, height: int, t: int = 0) -> bytes:
        return self._inner.shoot(x, y, zoom, width, height, t)


class Canvas:
    """Renders, animations and canvases placed with x, y, scale, z, visibility, dim and transparency (each in
    [0, 1]). Items are named by paths through nested canvases ("dungeon5/enemies"). `focus` dims and/or fades all but
    some items, `set` changes one, `compose` draws a frame, `scene` makes it ready for cameras."""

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

    @property
    def animated(self) -> bool:
        return self._inner.animated

    def items(self, path: str | None = None) -> list[dict]:
        """The items of the canvas, or of the nested canvas at `path`."""
        return self._inner.items(path)

    def set(self, path: str, **changes) -> "Canvas":
        """Change an item: any of x, y, scale, z, visible, dim, dim_color, transparency."""
        self._inner.set(path, **changes)
        return self

    def focus(self, paths: str | list[str], dim: float = 0.0, transparency: float = 0.0) -> "Canvas":
        """Everything but the items at `paths` dimmed toward black by `dim` and `transparency` see-through, at every
        canvas on the way to them; those items as they are."""
        self._inner.focus([paths] if isinstance(paths, str) else list(paths), dim, transparency)
        return self

    def enemies(self, visible: bool) -> "Canvas":
        """Show or hide every `enemies` layer (overworld, dungeonN, and each dungeon of `dungeons`)."""
        for item in self.items():
            if item["name"] == "enemies":
                self.set("enemies", visible=visible)
            elif item["kind"] == "canvas" and any(i["name"] == "enemies" for i in self.items(item["name"])):
                self.set(f'{item["name"]}/enemies', visible=visible)
        return self

    def compose(self, t: int = 0) -> Render:
        width, height, rgba, rooms, key = self._inner.compose(t)
        return Render(f"canvas:{self.name}", width, height, rgba, rooms, key)

    def scene(self) -> Scene:
        return Scene(self._inner.scene())


def canvas(name: str, lit: bool = True, arrival: str = "up", spawn_cycle: int = 0, edge_cell: int = 0x40) -> Canvas:
    """The canvas `name` (one of CANVAS_NAMES): rooms as renders and each room's monsters in an `enemies` layer,
    placed as the game places them for Link arriving `arrival` (one of ARRIVALS: walking into the room up, down,
    left or right, the level's start, out of the room's cave) with SpawnCycle `spawn_cycle` (0-8) and
    CurEdgeSpawnCell `edge_cell`. `dungeons` holds the nine dungeon canvases."""
    return Canvas(_video.canvas(name, lit, arrival, spawn_cycle, edge_cell))


def assets_dir() -> Path:
    """Where renders, animations and composed canvases are kept: $TRIVIDEO_ASSETS, else the checkout's
    video/assets."""
    return Path(_video.assets_dir())

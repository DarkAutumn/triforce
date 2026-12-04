"""The triforce video's Python library (video/DESIGN.md). Renders, monster animations and canvases come from its own
Rust module, trivideo._video; each is a durable artifact under assets_dir() (a PNG and a JSON sidecar, named by the
key of its inputs), read back instead of drawn again. A Replay is a TFREPLAY played on the emulator as a live render.
A Stage is a render or a canvas made ready for cameras; scenes (video/scenes/*.scene) are in trivideo.scenes."""

import sys
from dataclasses import dataclass
from pathlib import Path

from trivideo import _video
from trivideo._video import (
    ARRIVALS, CANVAS_NAMES, CONTROLLER_ASPECT, CONTROLLER_DANGER_ASPECT, MONSTER_NAMES, RENDER_NAMES, WORLD_DUNGEONS,
    WORLD_OVERWORLD, WORLD_SIZE)

__all__ = [
    "ARRIVALS",
    "CANVAS_NAMES",
    "CONTROLLER_ASPECT",
    "CONTROLLER_DANGER_ASPECT",
    "MONSTER_NAMES",
    "RENDER_NAMES",
    "REPLAY_MODES",
    "WORLD_DUNGEONS",
    "WORLD_OVERWORLD",
    "WORLD_SIZE",
    "Canvas",
    "Render",
    "Replay",
    "Stage",
    "assets_dir",
    "canvas",
    "controller",
    "attention",
    "network_chart",
    "network_flight",
    "explode",
    "explode_progress",
    "follow_path",
    "game_started",
    "held_rooms",
    "hud",
    "index_progress",
    "highlights",
    "monster",
    "render",
    "replay",
    "replay_enemies",
    "replay_sound",
    "room_entries",
    "replay_frames",
    "room_names",
    "speed_badge",
    "room_path",
    "splits_panel",
]

#: How a replay is drawn: the whole screen as the game draws it, or the play area where its room is in the world.
REPLAY_MODES = ("as-played", "overlay")


def _say_a_stale_module():
    """Says on stderr when _video is not the build of this checkout's sources (`triforce.build.VIDEO`: built by hand,
    or its Rust changed since `triforce job build`): a picture drawn by older Rust than the code beside it."""
    try:
        from triforce import build  # noqa: PLC0415  (standard library only; absent outside a triforce venv)
    except ImportError:
        return
    problem = build.problem(Path(__file__).resolve().parents[3], build.VIDEO)
    if problem:
        print(f"trivideo: the built module is not this checkout's build: {problem}; rebuild with "
              f"`triforce job build --agent A --task T`", file=sys.stderr, flush=True)


_say_a_stale_module()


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


class Replay:
    """A replay played on the emulator, frame by frame, as a live render for a canvas (`Canvas.add`). Its frame `t`
    is the replay frame `replay_frame(t)` (frames left out with `skip_menus` / `skip_scrolls` don't count; a planned
    replay's by its plan); `position(t)` is where its picture is in its area, (x, y, width, height), None when it
    draws nothing; `frames()` the replay frame each of its frames shows (a planned replay's from its entry)."""

    def __init__(self, inner):
        self._inner = inner

    mode = property(lambda self: self._inner.mode)
    skip_menus = property(lambda self: self._inner.skip_menus)
    skip_scrolls = property(lambda self: self._inner.skip_scrolls)
    start = property(lambda self: self._inner.start)
    replay_frames = property(lambda self: self._inner.replay_frames)
    size = property(lambda self: self._inner.size)
    key = property(lambda self: self._inner.key)

    def replay_frame(self, t: int) -> int | None:
        return self._inner.replay_frame(t)

    def position(self, t: int) -> tuple[int, int, int, int] | None:
        return self._inner.position(t)

    def frames(self) -> list[int]:
        return self._inner.frames()

    def first_drawn(self, t: int = 0) -> int | None:
        """The first frame from `t` on that draws something: `t` as played; in an overlay the first showing a room (a
        power-on replay shows none through its title and file select)."""
        return self._inner.first_drawn(t)

    def reopen(self, mode: str, skip_menus: bool = False, skip_scrolls: bool = False, start: int = 0) -> "Replay":
        """The same replay drawn another way (as `replay` takes them), seeking at once to where this one has played
        (it keeps the marks this one made) instead of from power on."""
        return Replay(self._inner.reopen(mode, skip_menus, skip_scrolls, start))


def replay(path: str | Path, mode: str = "as-played", skip_menus: bool = False, skip_scrolls: bool = False,
           start: int = 0, highlights: bool = False, frames: list[int] | None = None, delay: int = 0,
           horizon: int | None = None) -> Replay:
    """The replay at `path` drawn `mode` (one of REPLAY_MODES: `as-played`, the whole 256 x 240 screen; `overlay`,
    the play area at its room in the world, WORLD_SIZE), from replay frame `start`, leaving out the menuing
    (`skip_menus`; an overlay always does) and the room scrolls (`skip_scrolls`); `highlights`: finding as it draws
    what the run was after, which `highlights` lights. With `frames` (increasing), planned: its frame `delay + i`
    shows replay frame `frames[i]`, nothing before `delay` or past the last (a scene's fast-forward, its end, a replay
    the scene comes to later). `horizon`: the replay frame its passes over the replay (its index, moments, HUD) stop
    at (None: its end), for a scene shown only to a place in the run. Another way of drawing a replay already open:
    `Replay.reopen`, which seeks at once to where the open one has played (and finds highlights if it did)."""
    return Replay(_video.replay(Path(path), mode, skip_menus, skip_scrolls, start, highlights, frames, delay,
                                horizon))


def room_entries(path: str | Path, horizon: int | None = None) -> list[tuple[int, int, int]]:
    """The rooms the replay at `path` plays in, in order: (the replay frame play first shows there, level, room); a
    cave or a cellar is not one; to replay frame `horizon` (None: its end). Read once and kept."""
    return _video.room_entries(Path(path), horizon)


def replay_frames(path: str | Path) -> int:
    """How many frames the replay at `path` has."""
    return _video.replay_frames(Path(path))


def highlights(replay: Replay, detail: int = 6) -> "Canvas":
    """What `replay` (opened with `highlights=True`) was after, lit in rainbow-gold over it: a canvas the size of the
    area it draws in (as played the screen, 256 x 240; an overlay the world, over its play area) drawn `detail` times
    finer, its frame t over the replay's frame t."""
    return Canvas(_video.highlights(replay._inner, detail))


def explode(path: str | Path, scrolls: bool = True, caves: bool = True, curtains: bool = True,
            blank_screens: bool = False, start: int = 0, map: str = "world",
            hold: tuple[int, int] | None = None) -> tuple["Canvas", list[tuple[int, int, int]]]:
    """The replay at `path` exploded: a canvas of `map` (`world`: WORLD_SIZE; `overworld`, `dungeons`: those
    canvases' size, from their top-left) with every room the replay plays in there, all at once, each looping its own
    frames (every visit's, one after another, the menuing left out, the room scrolls kept with `scrolls`, the caves
    with `caves`, the curtains (a level's, the end of a level's, the ending's) with `curtains`, their frames left out
    without it, the blank screens of going into or out of a cave or cellar with `blank_screens`), set so that the
    first frame of a room's first visit shows on the frame the replay reaches it: follow Link and the game plays as it
    was played. `hold` (frames: under, to): a room whose loop is shorter than `under` holds its last frame until its
    loop lasts `to`. Frame 0 is the first frame drawn at or after replay frame `start`. The replay is played once
    (some 40 seconds for a whole game; `explode_progress()`), kept under the assets folder and in memory while
    anything holds it. Also returns every room: (level, room, frames in its loop)."""
    inner, rooms = _video.explode(Path(path), scrolls, caves, curtains, blank_screens, start, map, hold)
    return Canvas(inner), rooms


def game_started(path: str | Path) -> int:
    """The replay frame the game of the replay at `path` starts on: the first past the title and the file menu, just
    after Start is pressed on the file to play (a replay from a state already playing: 0). Read once and kept."""
    return _video.game_started(Path(path))


def explode_progress() -> tuple[int, int]:
    """How far the replay being exploded has got: (replay frame, frames)."""
    return _video.explode_progress()


def controller(replay: Replay, width: int, detail: int = 1, frames: list[int] | None = None,
               danger: bool = False, font: str = "game") -> "Canvas":
    """The controller of `replay`: a canvas of an NES pad `width` pixels wide (CONTROLLER_ASPECT of it high), drawn
    `detail` times finer than that (sharp beside a game scaled up), its frame t lighting the buttons held on replay
    frame `frames[t]` (by default the one `replay`'s frame t shows: frames it leaves out are left out here too);
    `danger`: a tray below it (CONTROLLER_DANGER_ASPECT of the width tall in all) showing how likely the network saw
    Link hit moving, attacking and using his item, each way (its hit head, recorded), labelled in `font`."""
    return Canvas(_video.controller(replay._inner, width, detail, frames, danger, font))


def network_chart(replay: Replay, capture: str | Path, width: int, height: int, frames: list[int] | None = None,
                  font: str = "game") -> "Canvas":
    """The whole network deciding (`trivideo.network.capture`'s file of `replay`'s run): what it sees, its filters,
    Link's attention, its trunk, its towers and what it decides, a canvas `width` x `height` (designed at 1920 x
    1080); frame t is the decision in force at replay frame `frames[t]`, a new one sweeping in left to right."""
    return Canvas(_video.network_chart(replay._inner, Path(capture), width, height, frames, font))


def attention(replay: Replay, capture: str | Path, windows: list[tuple[str, int, int]], detail: int = 4) -> "Canvas":
    """Link's attention over `replay` (in the world), from its capture: in each window (`entities` or `map`, replay
    frames from, until) lines to the entities he attends to, or the map's saliency; a canvas the replay's area."""
    return Canvas(_video.attention(replay._inner, Path(capture), windows, detail))


def network_flight(path: str | Path, width: int, height: int, frames: int, start: int = 0,
                   font: str = "game") -> "Canvas":
    """The flight over a network's weights (the plane `trivideo.network.weights` writes): a canvas `width` x `height`
    whose frames from scene frame `start` on are the flight, `frames` long: close enough to read the weights' values,
    then zooming out over the whole network, a count of the numbers on the screen at the bottom, in `font`."""
    return Canvas(_video.network_flight(Path(path), width, height, frames, start, font))


def replay_sound(replay: Replay, music: bool = True, effects: bool = True, heart_beep: bool = True,
                 mixes: bytes | None = None) -> bytes:
    """The game's sound on `replay`'s frames (frames it leaves out leave their sound out): 16-bit little-endian mono
    samples at 48 kHz, 800 a frame; the songs (`music`), the sound effects (`effects`) and among them the low-hearts
    beep (`heart_beep`) each on or off, or `mixes` one byte a frame of the replay's own (bit 0 the songs, 1 the
    effects, 2 the beep). Made once (one pass over the replay) and kept under assets_dir()/sound/."""
    return _video.replay_sound(replay._inner, music, effects, heart_beep, None if mixes is None else list(mixes))


def splits_panel(replay: Replay, splits: list[tuple], width: int, height: int, detail: int = 1, font: str = "game",
                 bold: str | None = None, title: str = "", subtitle: str = "",
                 frames: list[int] | None = None) -> "Canvas":
    """A speedrun's splits for `replay`'s run: a canvas of a panel `width` x `height` pixels drawn `detail` times
    finer, its frame t the panel at replay frame `frames[t]` (by default the one `replay`'s frame t shows; the run's
    time: frames left out are counted; past the last, the last). `splits`: (name, level or None for Zelda, the world
    record's time there in seconds, a boss's name or None); fonts a file's path or `game` (the game's own tiles)."""
    return Canvas(_video.splits_panel(replay._inner, splits, width, height, detail, font, bold, title, subtitle,
                                      frames))


def room_names(replay: Replay, names: dict[tuple[int, int], str], width: int, height: int, detail: int = 1,
               font: str = "game", frames: list[int] | None = None) -> "Canvas":
    """The names (by level and room) of the rooms `replay`'s run comes into, each on a plate `width` x `height`
    pixels drawn `detail` times finer that fades in, holds and fades out; frame t is replay frame `frames[t]` (by
    default the one `replay`'s frame t shows)."""
    return Canvas(_video.room_names(replay._inner, names, width, height, detail, font, frames))


def speed_badge(speeds: list[float], width: int, height: int, detail: int = 1, font: str = "game") -> "Canvas":
    """The speed a run plays at on a plate like a room name's, `width` x `height` pixels drawn `detail` times finer:
    frame t says `speeds[t]` (`3X >>`) while it is not 1, fading in and out at each stretch's ends."""
    return Canvas(_video.speed_badge(speeds, width, height, detail, font))


def hud(replay: Replay, width: int, height: int, frames: list[int] | None = None, font: str = "game") -> "Canvas":
    """Our HUD of `replay`'s run, a canvas `width` x `height` pixels (designed at 1152 x 288): the monsters on screen
    and their next drops, the fairy, 10th-kill and drop-cycle counters, the run's items (greyed until held, the B item
    boxed), rupees, keys, bombs and hearts; frame t is replay frame `frames[t]` (by default the one `replay`'s frame
    t shows). The first call for a replay reads it once (some 30 seconds), kept under assets_dir()."""
    return Canvas(_video.hud(replay._inner, width, height, frames, font))


def monster(name: str, level: int | None = None, room: int | None = None) -> "Canvas":
    """A monster (one of MONSTER_NAMES) as the game draws it, animating, in the first room the game spawns it in, or
    in `level`'s `room` (that room's palette)."""
    return Canvas(_video.monster(name, level, room))


class Stage:
    """A render or a canvas made ready for cameras. `shoot(x, y, zoom, width, height, t=0)`: RGBA bytes of what a
    camera sees at frame `t` with the picture point (x, y) at its top-left corner and `zoom` output pixels per
    picture pixel (any positive number): each output pixel the area-weighted average of the pixels it covers (linear
    light; exact nearest-neighbour at a whole-number zoom on whole pixels), transparent outside. `period`: the frames
    after which everything in it has looped (1 when nothing moves); `live`: something in it changes without a period
    (a replay, items shown for a time); `in_order`: its frames must be asked for one after another (a replay is on
    it)."""

    def __init__(self, inner):
        self._inner = inner

    @classmethod
    def of_render(cls, render: Render) -> "Stage":
        return cls(_video.Stage.of_image(render.width, render.height, render.rgba, render.rooms))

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
    def live(self) -> bool:
        return self._inner.live

    @property
    def in_order(self) -> bool:
        return self._inner.in_order

    @property
    def rooms(self) -> list[tuple[int, int, int, int]]:
        return self._inner.rooms

    def shoot(self, x: float, y: float, zoom: float, width: int, height: int, t: int = 0) -> bytes:
        return self._inner.shoot(x, y, zoom, width, height, t)


class Canvas:
    """Renders, animations, replays and canvases placed with x, y, scale, z, visibility, dim and transparency (each
    in [0, 1]). Items are named by paths through nested canvases ("dungeons/dungeon5"). `add` and `remove` put items
    on and off, `focus` dims and/or fades all but some items, `set` changes one, `compose` draws a frame, `stage`
    makes it ready for cameras."""

    def __init__(self, inner):
        self._inner = inner

    @classmethod
    def empty(cls, name: str, width: int, height: int) -> "Canvas":
        return cls(_video.Canvas.empty(name, width, height))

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

    def add(self, name: str, content: "Canvas | Replay | str", x: int = 0, y: int = 0, z: int = 0, scale: int = 1,
            lit: bool = True) -> "Canvas":
        """Put `content` on as item `name`: a Canvas (as it is now), a Replay, or a render's name (drawn `lit`),
        its top-left at (x, y), on layer `z`, scaled by the whole number `scale`."""
        inner = content._inner if isinstance(content, (Canvas, Replay)) else content
        self._inner.add(name, inner, x, y, z, scale, lit)
        return self

    def remove(self, name: str) -> "Canvas":
        self._inner.remove(name)
        return self

    def set(self, path: str, **changes) -> "Canvas":
        """Change an item: any of x, y, scale, z, visible, dim, dim_color, transparency, animation_speed (how fast
        the animations in it run: 1 the game's speed, 0.5 half)."""
        self._inner.set(path, **changes)
        return self

    def focus(self, paths: str | list[str], dim: float = 0.0, transparency: float = 0.0) -> "Canvas":
        """Everything but the items at `paths` dimmed toward black by `dim` and `transparency` see-through, at every
        canvas on the way to them; those items as they are."""
        self._inner.focus([paths] if isinstance(paths, str) else list(paths), dim, transparency)
        return self

    def compose(self, t: int = 0) -> Render:
        width, height, rgba, rooms, key = self._inner.compose(t)
        return Render(f"canvas:{self.name}", width, height, rgba, rooms, key)

    def stage(self) -> Stage:
        return Stage(self._inner.stage())


def canvas(name: str, lit: bool = True, arrival: str = "up", spawn_cycle: int = 0, edge_cell: int = 0x40) -> Canvas:
    """The canvas `name` (one of CANVAS_NAMES): a map's rooms as renders (`overworld`, `dungeonN`, `dungeons`), or
    the monsters of those rooms alone (`overworld-enemies`, `dungeonN-enemies`, `dungeons-enemies`: the same size,
    to lay over the map on a layer of its own), placed as the game places them for Link arriving `arrival` (one of
    ARRIVALS: walking into the room up, down, left or right, the level's start, out of the room's cave) with
    SpawnCycle `spawn_cycle` (0-8) and CurEdgeSpawnCell `edge_cell`. `dungeons` holds the nine dungeon canvases."""
    return Canvas(_video.canvas(name, lit, arrival, spawn_cycle, edge_cell))


def assets_dir() -> Path:
    """Where renders, animations and composed canvases are kept: $TRIVIDEO_ASSETS, else the checkout's
    video/assets."""
    return Path(_video.assets_dir())


def replay_enemies(replay: Replay, clouds: bool = False) -> Canvas:
    """The monsters `replay` is going to meet, a canvas the world's size (WORLD_SIZE): each room it visits shows the
    monsters of its next visit where they spawned in the replay, nothing while the replay is in the room and nothing
    after its last visit; rooms it never visits stay empty. Timed by `replay`'s own frames (its start, the frames it
    leaves out). `clouds`: each monster's spawn cloud (at its fullest, held) instead of the monster. The first call for
    a replay makes its index (`index_progress()`; one pass over it, some 25 seconds, the parts between the states it
    recorded side by side when it has any: some 8 seconds for the corpus's golden run), kept under assets_dir()."""
    return Canvas(_video.replay_enemies(replay._inner, clouds))


def follow_path(replay: Replay):
    """The path a camera follows Link along through `replay` (an overlay: in the world), one place a frame of its own
    timeline: `.at(t)` -> (x, y) to centre on, None where it draws nothing. Link stays in the middle while he walks;
    a jump of his (a doorway with the scrolls left out, 16 pixels; a knock back) is a glide eased over 32 frames
    around it; a cut (a cave, the screen wrap) moves the camera at once. Uses the replay's index (see
    replay_enemies)."""
    return _video.follow_path(replay._inner)


def room_path(replay: Replay):
    """The path a camera follows the room along through `replay` (an overlay: in the world), one place a frame of its
    own timeline: `.at(t)` -> (x, y), the middle of the play area as the overlay draws it (so through a room scroll
    the camera moves from the room left to the room entered in the scroll's own frames), None where it draws nothing.
    Uses the replay's index (see replay_enemies)."""
    return _video.room_path(replay._inner)


def held_rooms(replay: Replay) -> Canvas:
    """The rooms `replay` (an overlay) leaves, each as it left it (its last frame there with the room at rest: a
    bombed wall open, the monsters it killed gone), on a canvas the world's size: each shown, where the room is, from
    the frame the run leaves it until it leaves it again, on `replay`'s own timeline (a planned replay's from its
    entry; the room it ends in from its end). Its pictures are rendered once and kept under assets_dir()."""
    return Canvas(_video.held_rooms(replay._inner))


def index_progress() -> tuple[int, int]:
    """How far the replay index being made has got: (frame, frames)."""
    return _video.index_progress()

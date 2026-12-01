"""Scenes (video/DESIGN.md "Scenes"): a `.scene` file read into a spec, its shots resolved to the cameras on the
screen frame by frame, and the frames rendered.

A scene file is YAML (background-song, canvases, cameras, panels, shots) up to a line `---`, then the script as plain
prose: `@` and a moment (`moment`: `@0:42`, `@0:42.5`, `@2520f`, a place in the run `@ox77`, `@3x5b#2`, `@ox77#2+100`),
optionally followed by `[path/to/recording.wav]`, starts a cue, the lines under it are its text."""

from __future__ import annotations

import hashlib
import math
import re
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from trivideo import runs

SCREEN = (1920, 1080)
FPS = 60
SLOWEST = 1 / FPS  # a stretch's slowest speed: a game frame a second
UNTIL_LIMIT = 36_000  # frames an `until` may take before it is an error (10 minutes)
SCENES_DIR = Path(__file__).resolve().parents[2] / "scenes"
REPO = Path(__file__).resolve().parents[3]  # replay paths are relative to the checkout
RENDER_BATCH = 120  # frames rendered at a time

ANCHORS = ("left", "right", "center", "top", "bottom", "top-left", "top-right", "bottom-left", "bottom-right")
FITS = ("height", "width", "all")
CAMERA_PROPERTIES = ("left", "top", "width", "height", "right", "bottom", "x", "y", "zoom", "done")
CANVAS_PROPERTIES = ("left", "top", "width", "height", "right", "bottom")
COMPARISONS = ("=", "<", "<=", ">", ">=")
EPSILON = 1e-6
# How a replay item is drawn: in the world, its play area over the room it is in, a camera following it on the room
# (`follow-room`, moving to the next room through a scroll's frames) or on Link (`follow-link`); the whole screen
# (`as-played`); every room at once (`explode`).
REPLAY_MODES = ("follow-room", "follow-link", "as-played", "explode")
IN_THE_WORLD = ("follow-room", "follow-link")
FIRST_DRAWN = "first-drawn"
# A replay item started on its game's first frame past the title and the file menu (`skip-title-screen: true`).
GAME_START = "game-start"

DURATION = re.compile(r"^(\d+(?:\.\d+)?)(s|f)$")
CUE = re.compile(r"^@(.+?)(?:\s+\[([^\]]+)\])?$")
CLOCK = re.compile(r"^(\d+):([0-5]\d)(?:\.(\d{1,3}))?$")
TERM = re.compile(r"^(?:(\d+(?:\.\d+)?)|([A-Za-z0-9_][A-Za-z0-9_-]*)\.([a-z]+))$")


def _builtin_canvases() -> frozenset[str]:
    from trivideo._video import CANVAS_NAMES  # noqa: PLC0415  (the built-in names come from the module)

    return frozenset(CANVAS_NAMES)


BUILTIN_CANVASES = _builtin_canvases()


def _songs() -> tuple[str, ...]:
    from trivideo._video import SONGS  # noqa: PLC0415

    return tuple(SONGS)


SONGS = _songs()


def _monsters() -> tuple[str, ...]:
    from trivideo._video import MONSTER_NAMES  # noqa: PLC0415

    return tuple(MONSTER_NAMES)


MONSTERS = _monsters()


def font_files(spec: str) -> tuple[str, str]:
    """A font's regular and bold files: `game` (the game's own tiles, `trivideo.splits_panel`), a font file's path
    (both; a relative one under `video/`, like recordings), or a family fontconfig knows (`FiraCode Nerd Font`,
    `Noto Sans`)."""
    import subprocess  # noqa: PLC0415

    if spec == "game":
        return spec, spec
    file = Path(spec) if Path(spec).is_absolute() else REPO / "video" / spec
    if file.is_file():
        return str(file), str(file)

    def match(pattern: str) -> tuple[str, str]:
        try:
            out = subprocess.run(["fc-match", "-f", "%{file}\n%{family}", pattern], capture_output=True, text=True,
                                 check=True).stdout
        except (OSError, subprocess.CalledProcessError) as error:
            raise SceneError(f"font {spec!r}: fontconfig can't find it ({error})") from None
        file, _, family = out.partition("\n")
        return file, family

    regular, family = match(spec)
    if spec.lower() not in [f.strip().lower() for f in family.split(",")]:
        raise SceneError(f"font {spec!r}: no such font (fontconfig offers {family!r}); name game, a family or a file")
    return regular, match(f"{spec}:bold")[0]


_CANONICAL: dict[tuple[int, int], str] | None = None


def canonical_room_names() -> dict[tuple[int, int], str]:
    """The rooms with a canonical name (`triforce/game.yaml`'s `name:` ending in `*`, the owner's), by (level, room),
    without the `*`."""
    global _CANONICAL  # noqa: PLW0603
    if _CANONICAL is None:
        rooms = yaml.safe_load((REPO / "triforce" / "game.yaml").read_text())["rooms"]
        _CANONICAL = {(r["level"], int(str(r["location"]), 16)): r["name"].strip().rstrip("*").strip()
                      for r in rooms if str(r.get("name") or "").strip().endswith("*")}
    return _CANONICAL


class SceneError(ValueError):
    """A scene file that can't be read: the message names the file and its line, or the key."""


@dataclass(frozen=True)
class Item:
    """One thing on a canvas of the file: another canvas (`canvas`), or a replay (`replay`, a path relative to the
    checkout) drawn `mode` (REPLAY_MODES) from replay frame `start` (`first-drawn`: the first frame that draws
    anything; `game-start`, `skip-title-screen: true`: the first frame past the title and the file menu, just after
    Start begins the game; a place in the run, `runs.Position`: `3x4d-10`), with or without its menuing and room
    scrolls, to `until` (a place in the run: it stops drawing there), its stretches `play` faster or with other sound;
    in the world with `hold_rooms`, each room it leaves held as it left it, under it (`trivideo.held_rooms`). A replay
    plays on the scene's clock: its frame t is the scene's frame t, or, one a camera jumps to, from the frame of the
    jump. `name`: what cameras and panels follow it by, and jumps go to.
    `explode`: every room of `map` it plays in at once, each looping its own frames (`trivideo.explode`), never
    menuing; `caves: false` leaves the caves out, `curtains: false` the curtains (a level's, from the black of the
    level loading to the room open; the end of a level's and the ending's closing), `blank-screens: true` keeps the
    blank screens of going into or out of a cave or cellar; `hold` (frames: under, to) holds a short room's last
    frame. A monster (`monster`, a name of MONSTERS) is drawn as the game draws it, animating, in `level`'s `room`,
    else in the first room the game spawns it in (`level`'s own rooms first, for its palette). `weights`: a flight
    over the weights of the network that plays that replay (`trivideo.network_flight`), `size` (width, height) big,
    starting at the scene time `from` and taking `over` (a close view held, the zoom out, the whole held). A replay in
    the world may show the network's `attention` over it in stretches of its run (`Attention`). `x` and `y` are
    numbers or expressions (`Length`)."""
    canvas: str | None = None
    x: "Length" = 0
    y: "Length" = 0
    z: int = 0
    scale: int = 1
    dim: float = 0.0
    transparency: float = 0.0
    animation_speed: float = 1.0
    replay: str | None = None
    name: str | None = None
    mode: str = "follow-room"
    menus: bool = True
    scrolls: bool = True
    caves: bool = True
    curtains: bool = True
    blank_screens: bool = False
    map: str = "world"
    hold: tuple[int, int] | None = None
    start: "int | str | runs.Position" = FIRST_DRAWN
    until: "int | runs.Position | None" = None
    play: tuple["Play", ...] = ()
    hold_rooms: bool = False
    highlights: int | None = None  # the detail a replay's highlights are drawn at, None: none
    sound: "GameSound | None" = None  # the game's own sound on the replay's frames, None: silent
    monster: str | None = None
    monster_room: tuple[int | None, int | None] = (None, None)  # a monster's level and room
    attention: tuple["Attention", ...] = ()
    weights: str | None = None  # the replay whose network's weights it shows
    flight: tuple[int, int, int, int] = (1920, 1080, 0, 1800)  # a weights flight's width, height, start, frames


@dataclass(frozen=True)
class Attention:
    """Where the network's attention is drawn over a replay in the world (`trivideo.attention`): `show` `entities`
    (lines from Link to what he attends to) or `map` (how much each part of the room moved the action taken), from
    the place `start` in its run to `end` (not included; None: its end)."""
    show: str
    start: "runs.Position | int"
    end: "runs.Position | int | None" = None


@dataclass(frozen=True)
class GameSound:
    """What a replay sounded like as it was played, on the frames it shows (frames left out leave their sound out):
    the songs (`music`), the sound effects (`effects`) and among them the low-hearts beep (`low_health_beep`), each
    on or off, at `volume`."""
    music: bool = True
    effects: bool = True
    low_health_beep: bool = True
    volume: float = 1.0

    @property
    def mix(self) -> int:
        """Its parts as one byte (`runs.MUSIC`, `runs.EFFECTS`, `runs.BEEP`)."""
        return ((runs.MUSIC if self.music else 0) | (runs.EFFECTS if self.effects else 0)
                | (runs.BEEP if self.low_health_beep else 0))


@dataclass(frozen=True)
class Play:
    """A stretch of a replay (from the place `start` in its run to `end`, not included) played `speed` times as fast:
    above 1 its frames between left out, below 1 slow motion, each frame shown 1 / `speed` times (its sound stretched
    over them, lower); with the parts of its sound in `sound` (each None: as the replay's own)."""
    start: "int | runs.Position"
    end: "int | runs.Position"
    speed: float = 1.0
    music: bool | None = None
    effects: bool | None = None
    low_health_beep: bool | None = None

    def mix(self, sound: "GameSound | None") -> int | None:
        """The parts heard in the stretch (None: the replay's own all through)."""
        if (self.music, self.effects, self.low_health_beep) == (None, None, None):
            return None
        own = sound or GameSound()
        return GameSound(own.music if self.music is None else self.music,
                         own.effects if self.effects is None else self.effects,
                         own.low_health_beep if self.low_health_beep is None else self.low_health_beep).mix


@dataclass(frozen=True)
class Split:
    """One split: its name, level (None: Zelda), the world record's time there (seconds), its boss (a name of
    MONSTERS) or None."""
    name: str
    level: int | None
    wr: float
    boss: str | None = None


@dataclass(frozen=True)
class Panel:
    """A panel on the screen (not in any canvas), over every camera: the run of `follow` (a camera: the run it shows;
    or a replay item's name) as `content` shows it: `splits` (a speedrun's splits against the record, `splits`, with
    `title` and `subtitle`), `controller` (the NES pad, its buttons lit frame for frame; as tall as its width makes
    it), `room-names` (each named room's name on a plate as Link comes in), `hud` (our HUD: the drops, the counters,
    the items, rupees, keys, bombs and hearts; `trivideo.hud`), `speed` (the speed the run plays at, `3X >>`, on a
    plate like a room name's while it is not the game's; `trivideo.speed_badge`), `network` (the network deciding,
    the whole of it, `trivideo.network_chart`). Its top-left at `x`, `y` on the screen (screen pixels), `width` x
    `height` of its own pixels (each `scale` screen pixels wide: a panel drawn in the game's pixels beside a game
    zoomed 4.5 takes 4.5), drawn `detail` times finer, in `font`; shown from `start` to `end` (scene frames, or a place
    in the run it follows: `runs.Position`; None: the scene's start, its end); `z` orders panels. A controller with
    `danger` has a tray below it: how likely the network saw Link hit moving, attacking and using his item, each way."""
    name: str
    content: str
    follow: str
    x: int
    y: int
    width: int
    height: int | None = None
    scale: float = 1.0
    z: int = 0
    detail: int = 1
    font: str = "game"
    title: str = ""
    subtitle: str = ""
    splits: tuple[Split, ...] = ()
    start: "int | runs.Position | None" = None
    end: "int | runs.Position | None" = None
    danger: bool = False


@dataclass(frozen=True)
class BackgroundSong:
    """One of the game's songs (SONGS) under the whole scene, apart from any replay, at `volume`; looping, or once
    through (until it ends or starts over)."""
    song: str
    volume: float = 1.0
    loop: bool = True


@dataclass(frozen=True)
class Move:
    kind: str  # "pan" or "hold"
    anchor: object = None  # a pan's anchor
    speed: float | None = None  # a pan by speed: NES pixels a second
    frames: int | None = None  # a pan's `over`, a hold's length


@dataclass(frozen=True)
class CameraSpec:
    """A camera on a canvas, `size` pixels on the screen: placed by `fit` or `zoom`, `start` and its `moves`; or
    following Link (`follow`: a replay item's name; `zoom` 1 fits a room's play area exactly across its narrower way)
    through that run and the runs its `jumps` go to."""
    name: str
    canvas: str
    size: tuple[int, int]
    fit: str | None
    zoom: float | None
    start: object
    moves: tuple[Move, ...]
    follow: str | None = None
    jumps: tuple[runs.Jump, ...] = ()


@dataclass(frozen=True)
class Placement:
    camera: str
    x: int = 0
    y: int = 0
    z: int = 0


@dataclass(frozen=True)
class Shot:
    name: str
    show: tuple[Placement, ...]
    frames: int | None  # from `for`
    until: tuple[str, ...]


@dataclass(frozen=True)
class Cue:
    """A cue of the script: when it starts, `seconds` from the scene's start (a time's or a scene frame's; None until
    `timed_cues` resolves a place), or the place in the run it starts at (`place`); its text, its line, its
    recording."""
    seconds: float | None
    text: str
    line: int
    file: str | None = None
    place: runs.Position | None = None

    @property
    def stamp(self) -> str:
        """How it is written (`@1:02.500`, `@3x5b#2`), a place's time after it once resolved."""
        time = None
        if self.seconds is not None:
            minutes, seconds = divmod(self.seconds, 60)
            fraction = round((seconds - int(seconds)) * 1000)
            time = f"{int(minutes)}:{int(seconds):02d}" + (f".{fraction:03d}" if fraction else "")
        if self.place is None:
            return f"@{time}"
        return f"@{self.place}" + (f" ({time})" if time else "")


@dataclass
class Spec:
    name: str
    path: str
    canvases: dict[str, list[Item]]
    cameras: dict[str, CameraSpec]
    shots: list[Shot]
    cues: list[Cue]
    definition: str
    background_song: BackgroundSong | None = None
    panels: list[Panel] = field(default_factory=list)


# --- reading -------------------------------------------------------------------------------------------------------


def duration(value, where: str = "duration") -> int:
    """Frames from `8.7s`, `87f` or a bare number of seconds."""
    if isinstance(value, bool):
        raise SceneError(f"{where}: {value!r} is not a duration (8.7s, 87f or a number of seconds)")
    if isinstance(value, (int, float)):
        seconds = float(value)
        frames = round(seconds * FPS)
    else:
        match = DURATION.match(str(value).strip())
        if not match:
            raise SceneError(f"{where}: {value!r} is not a duration (8.7s, 87f or a number of seconds)")
        number, unit = match.groups()
        if unit == "f":
            if "." in number:
                raise SceneError(f"{where}: {value!r}: frames are a whole number")
            frames = int(number)
        else:
            frames = round(float(number) * FPS)
    if frames < 1:
        raise SceneError(f"{where}: {value!r} is less than one frame")
    return frames


def scene_path(name: str) -> Path:
    """The file of scene `name` (`video/scenes/<name>.scene`), or `name` itself when it is a file."""
    path = Path(name)
    if path.suffix and path.is_file():
        return path
    path = SCENES_DIR / f"{name}.scene"
    if path.is_file():
        return path
    found = sorted(p.stem for p in SCENES_DIR.glob("*.scene"))
    raise SceneError(f"no scene {name!r}; scenes: {', '.join(found) or 'none'} (in {SCENES_DIR})")


def load(name: str) -> Spec:
    path = scene_path(name)
    return parse(path.read_text(encoding="utf-8"), path.stem, str(path))


def _keys(where: str, mapping: dict, allowed: tuple[str, ...], required: tuple[str, ...] = ()):
    if not isinstance(mapping, dict):
        raise SceneError(f"{where}: expected a mapping of {', '.join(allowed)}")
    unknown = [k for k in mapping if k not in allowed]
    if unknown:
        raise SceneError(f"{where}: unknown key {unknown[0]!r}; known: {', '.join(allowed)}")
    for key in required:
        if key not in mapping:
            raise SceneError(f"{where}: {key} is required")


def _int(where: str, value, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SceneError(f"{where}: {value!r} is not a whole number")
    if minimum is not None and value < minimum:
        raise SceneError(f"{where}: {value} is less than {minimum}")
    return value


def _number(where: str, value, positive: bool = False, unit: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SceneError(f"{where}: {value!r} is not a number")
    if positive and value <= 0:
        raise SceneError(f"{where}: {value} is not above 0")
    if unit and not 0 <= value <= 1:
        raise SceneError(f"{where}: {value} is not between 0 and 1")
    return float(value)


Length = float | tuple[str, ...]
"""A number, or a sum (`tokens`) of numbers and `<canvas>.<property>` terms joined by ` + ` or ` - `, worked out once
the canvases' sizes are known: `x: overworld-alive.width`."""


def _length(where: str, value) -> Length:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        tokens = tuple(value.split())
        if tokens and len(tokens) % 2 == 1 and all(t in ("+", "-") for t in tokens[1::2]) and all(
                TERM.match(t) for t in tokens[::2]):
            return tokens
    raise SceneError(f"{where}: {value!r} is not a number or a sum like overworld-alive.width + 256 (a canvas's "
                     f"{', '.join(CANVAS_PROPERTIES)}; spaces around + and -)")


def _named(value: Length) -> list[tuple[str, str]]:
    """The canvases (and properties) a length names."""
    if not isinstance(value, tuple):
        return []
    return [(m.group(2), m.group(3)) for m in map(TERM.match, value[::2]) if m.group(2) is not None]


def _check_length(where: str, value: Length, canvases) -> None:
    for name, prop in _named(value):
        if name not in canvases:
            raise SceneError(f"{where}: no canvas {name!r}")
        if prop not in CANVAS_PROPERTIES:
            raise SceneError(f"{where}: {name}.{prop}: a canvas has {', '.join(CANVAS_PROPERTIES)}")


def resolve(value: Length, canvas_sizes: dict[str, tuple[int, int]]) -> float:
    """A length's value with the canvases' sizes known."""
    return float(value) if not isinstance(value, tuple) else _sum(list(value), {}, canvas_sizes)


@dataclass(frozen=True)
class Edges:
    """An anchor by where the camera's edges go: `left`, `top` its top-left, `right`, `bottom` its other side (each a
    length or None: that axis as it is)."""
    left: Length | None = None
    right: Length | None = None
    top: Length | None = None
    bottom: Length | None = None

    def lengths(self) -> list[Length]:
        return [v for v in (self.left, self.right, self.top, self.bottom) if v is not None]


def _anchor(where: str, value):
    if isinstance(value, str) and value in ANCHORS:
        return value
    if isinstance(value, list) and len(value) == 2:
        return Edges(left=_length(f"{where}[0]", value[0]), top=_length(f"{where}[1]", value[1]))
    if isinstance(value, dict) and value:
        _keys(where, value, ("left", "right", "top", "bottom"))
        if "left" in value and "right" in value or "top" in value and "bottom" in value:
            raise SceneError(f"{where}: one of left and right, one of top and bottom")
        return Edges(**{k: _length(f"{where}.{k}", v) for k, v in value.items()})
    raise SceneError(f"{where}: {value!r} is not an anchor ({', '.join(ANCHORS)}, [x, y], or the camera's edges as "
                     f"{{left|right: x, top|bottom: y}})")


def _split(text: str) -> tuple[str, str | None, int]:
    """The definition, the script (None without `---`) and the line the script starts after."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.rstrip() == "---":
            return "\n".join(lines[:i]), "\n".join(lines[i + 1:]), i + 1
    return text, None, len(lines)


def parse(text: str, name: str, path: str = "<scene>") -> Spec:
    """A scene file's text read into a spec; every problem is a SceneError naming the file and its line or key."""
    definition, script, script_line = _split(text)
    untabbed = "\n".join(re.sub(r"^\t+", lambda m: "  " * len(m.group(0)), line) for line in definition.splitlines())
    try:
        data = yaml.safe_load(untabbed) or {}
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        where = f"{path}:{mark.line + 1}" if mark is not None else path
        raise SceneError(f"{where}: {getattr(error, 'problem', None) or error}") from None
    try:
        spec = _definition(data, name, path, definition)
    except SceneError as error:
        raise SceneError(f"{path}: {error}") from None
    spec.cues = _script(script, path, script_line) if script is not None else []
    return spec


def _bool(where: str, value) -> bool:
    if not isinstance(value, bool):
        raise SceneError(f"{where}: {value!r} is not true or false")
    return value


ITEM_KEYS = ("x", "y", "z", "scale", "dim", "transparency")
CANVAS_ITEM_KEYS = ("canvas", *ITEM_KEYS, "animation-speed")
MONSTER_ITEM_KEYS = ("monster", "level", "room", *ITEM_KEYS, "animation-speed")
EXPLODE_ONLY_KEYS = ("caves", "curtains", "blank-screens", "map", "hold-short-rooms")
PLAYED_ONLY_KEYS = ("name", "until", "play", "highlights", "sound")  # what an exploded replay doesn't take
REPLAY_ITEM_KEYS = ("replay", "name", "mode", "menus", "scrolls", *EXPLODE_ONLY_KEYS, "highlights", "start",
                    "skip-title-screen", "until", "play", "sound", "hold-rooms", "attention", *ITEM_KEYS)
WEIGHTS_ITEM_KEYS = ("weights", "size", "from", "over", *ITEM_KEYS)
ATTENTION_KEYS = ("show", "from", "until")
ATTENTION_SHOWS = ("entities", "map")
GAME_SOUND_KEYS = ("music", "effects", "low-health-beep", "volume")
PLAY_KEYS = ("from", "to", "speed", "sound")
PANEL_KEYS = ("content", "follow", "x", "y", "width", "height", "scale", "z", "detail", "font", "title", "subtitle",
              "splits", "from", "until", "danger")
PANEL_CONTENTS = ("splits", "controller", "room-names", "hud", "speed", "network")
SPLIT_KEYS = ("name", "level", "wr", "boss")
MAPS = ("world", "overworld", "dungeons")
NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")


def _item(where: str, item) -> Item:
    kinds = ("canvas", "replay", "monster", "weights")
    if not isinstance(item, dict) or sum(k in item for k in kinds) != 1:
        raise SceneError(f"{where}: an item is - canvas: NAME, - replay: PATH, - monster: NAME or - weights: PATH")
    placed = dict(
        x=_length(f"{where}.x", item.get("x", 0)),
        y=_length(f"{where}.y", item.get("y", 0)),
        z=_int(f"{where}.z", item.get("z", 0)),
        scale=_int(f"{where}.scale", item.get("scale", 1), 1),
        dim=_number(f"{where}.dim", item.get("dim", 0), unit=True),
        transparency=_number(f"{where}.transparency", item.get("transparency", 0), unit=True))
    if "weights" in item:
        _keys(where, item, WEIGHTS_ITEM_KEYS)
        if not (REPO / str(item["weights"])).is_file():
            raise SceneError(f"{where}.weights: no replay {item['weights']} (paths are relative to {REPO})")
        size = item.get("size", [1920, 1080])
        if not isinstance(size, list) or len(size) != 2:
            raise SceneError(f"{where}.size: [width, height]")
        start = duration(item["from"], f"{where}.from") if "from" in item else 0
        flight = (_int(f"{where}.size", size[0], 1), _int(f"{where}.size", size[1], 1), start,
                  duration(item.get("over", "30s"), f"{where}.over"))
        return Item(weights=str(item["weights"]), flight=flight, **placed)
    if "canvas" in item:
        _keys(where, item, CANVAS_ITEM_KEYS)
        speed = _number(f"{where}.animation-speed", item.get("animation-speed", 1), positive=True)
        return Item(canvas=str(item["canvas"]), animation_speed=speed, **placed)
    if "monster" in item:
        _keys(where, item, MONSTER_ITEM_KEYS)
        name = str(item["monster"])
        if name not in MONSTERS:
            raise SceneError(f"{where}.monster: {name!r} is not one of {', '.join(MONSTERS)}")
        if "room" in item and "level" not in item:
            raise SceneError(f"{where}.room: a monster's room needs its level")
        level = _int(f"{where}.level", item["level"], 0) if "level" in item else None
        if level is not None and level > 9:
            raise SceneError(f"{where}.level: {level} is not 0 (the overworld) to 9")
        room = _int(f"{where}.room", item["room"], 0) if "room" in item else None
        if room is not None and room > 0x7F:
            raise SceneError(f"{where}.room: {room:#04x} is not a room (0x00-0x7f)")
        speed = _number(f"{where}.animation-speed", item.get("animation-speed", 1), positive=True)
        return Item(monster=name, monster_room=(level, room), animation_speed=speed, **placed)
    _keys(where, item, REPLAY_ITEM_KEYS)
    path = REPO / str(item["replay"])
    if not path.is_file():
        raise SceneError(f"{where}.replay: no replay {item['replay']} (paths are relative to {REPO})")
    mode = item.get("mode", "follow-room")
    if mode not in REPLAY_MODES:
        raise SceneError(f"{where}.mode: {mode!r} is not one of {', '.join(REPLAY_MODES)}")
    if "hold-rooms" in item and mode not in IN_THE_WORLD:
        raise SceneError(f"{where}.hold-rooms: only a replay in the world ({' or '.join(IN_THE_WORLD)}) holds rooms")
    if mode == "explode" and "menus" in item:
        raise SceneError(f"{where}.menus: an exploded replay never shows the menuing")
    for key in EXPLODE_ONLY_KEYS:
        if key in item and mode != "explode":
            raise SceneError(f"{where}.{key}: only an exploded replay (mode: explode) takes {key}")
    for key in PLAYED_ONLY_KEYS:
        if key in item and mode == "explode":
            raise SceneError(f"{where}.{key}: an exploded replay plays many moments at once; it takes no {key}")
    name = None
    if "name" in item:
        name = str(item["name"])
        if not NAME.match(name):
            raise SceneError(f"{where}.name: {name!r}: letters, digits, _ and -")
    sound = _game_sound(f"{where}.sound", item["sound"]) if "sound" in item else None
    highlights = None
    if "highlights" in item:
        hw = f"{where}.highlights"
        raw = item["highlights"]
        if isinstance(raw, bool):
            highlights = 6 if raw else None
        else:
            _keys(hw, raw, ("detail",))
            highlights = _int(f"{hw}.detail", raw.get("detail", 6), 1)
            if highlights > 12:
                raise SceneError(f"{hw}.detail: {highlights} is finer than 12 (3072 x 2880 for the screen)")
    start = item.get("start", FIRST_DRAWN)
    if "skip-title-screen" in item:
        if "start" in item:
            raise SceneError(f"{where}.skip-title-screen: a replay starts at its start: or after its title, not both")
        if _bool(f"{where}.skip-title-screen", item["skip-title-screen"]):
            start = GAME_START
    elif start != FIRST_DRAWN:
        start = _position(f"{where}.start", start)
    until = _position(f"{where}.until", item["until"]) if "until" in item else None
    plays = item.get("play") or []
    if not isinstance(plays, list):
        raise SceneError(f"{where}.play: a list of stretches (- from: 3x3d, to: 4x71, speed: 3)")
    play = tuple(_play(f"{where}.play[{i}]", raw) for i, raw in enumerate(plays))
    menus = mode != "explode" and _bool(f"{where}.menus", item.get("menus", True))
    world_map = item.get("map", "world")
    if world_map not in MAPS:
        raise SceneError(f"{where}.map: {world_map!r} is not one of {', '.join(MAPS)}")
    hold = None
    if "hold-short-rooms" in item:
        hw = f"{where}.hold-short-rooms"
        _keys(hw, item["hold-short-rooms"], ("under", "to"), ("under", "to"))
        hold = (duration(item["hold-short-rooms"]["under"], f"{hw}.under"),
                duration(item["hold-short-rooms"]["to"], f"{hw}.to"))
    attention = _attention(f"{where}.attention", item["attention"]) if "attention" in item else ()
    if attention and mode not in IN_THE_WORLD:
        raise SceneError(f"{where}.attention: only a replay in the world ({' or '.join(IN_THE_WORLD)}) shows it")
    return Item(replay=str(item["replay"]), name=name, mode=mode, menus=menus,
                scrolls=_bool(f"{where}.scrolls", item.get("scrolls", True)),
                caves=_bool(f"{where}.caves", item.get("caves", True)),
                curtains=_bool(f"{where}.curtains", item.get("curtains", True)),
                blank_screens=_bool(f"{where}.blank-screens", item.get("blank-screens", False)),
                map=world_map, hold=hold, start=start, until=until, play=play, highlights=highlights, sound=sound,
                hold_rooms=_bool(f"{where}.hold-rooms", item.get("hold-rooms", False)), attention=attention,
                **placed)


def _attention(where: str, raw) -> tuple[Attention, ...]:
    """A replay's attention windows: `- show: entities | map, from: PLACE, until: PLACE` (until optional)."""
    if not isinstance(raw, list) or not raw:
        raise SceneError(f"{where}: a list of stretches (- show: entities, from: 3x5b, until: 3x4d)")
    out = []
    for i, window in enumerate(raw):
        ww = f"{where}[{i}]"
        _keys(ww, window, ATTENTION_KEYS, ("show", "from"))
        if window["show"] not in ATTENTION_SHOWS:
            raise SceneError(f"{ww}.show: {window['show']!r} is not one of {', '.join(ATTENTION_SHOWS)}")
        end = _position(f"{ww}.until", window["until"]) if "until" in window else None
        out.append(Attention(str(window["show"]), _position(f"{ww}.from", window["from"]), end))
    return tuple(out)


def _position(where: str, value) -> runs.Position | int:
    try:
        return runs.position(value)
    except runs.RunError as error:
        raise SceneError(f"{where}: {error}") from None


def _game_sound(where: str, raw) -> GameSound:
    _keys(where, raw, GAME_SOUND_KEYS)
    sound = GameSound(music=_bool(f"{where}.music", raw.get("music", True)),
                      effects=_bool(f"{where}.effects", raw.get("effects", True)),
                      low_health_beep=_bool(f"{where}.low-health-beep", raw.get("low-health-beep", True)),
                      volume=_number(f"{where}.volume", raw.get("volume", 1), unit=True))
    if sound.low_health_beep and not sound.effects:
        raise SceneError(f"{where}.low-health-beep: the beep is one of the effects; it needs effects: true")
    return sound


def _play(where: str, raw) -> Play:
    """A stretch played faster or slower (`speed`: 2 twice as fast, 0.5 half as fast, at least SLOWEST: a game frame a
    second) or with other sound (`sound`: the parts to change)."""
    _keys(where, raw, PLAY_KEYS, ("from", "to"))
    if "speed" not in raw and "sound" not in raw:
        raise SceneError(f"{where}: a stretch changes its speed, its sound or both")
    speed = _number(f"{where}.speed", raw.get("speed", 1), positive=True)
    if speed < SLOWEST:
        raise SceneError(f"{where}.speed: {speed} is slower than a game frame a second (1/{FPS}); a stretch plays at "
                         f"{SLOWEST:.4f} or faster")
    parts: dict[str, bool] = {}
    if "sound" in raw:
        sw = f"{where}.sound"
        _keys(sw, raw["sound"], GAME_SOUND_KEYS[:3])
        parts = {key.replace("-", "_"): _bool(f"{sw}.{key}", value) for key, value in raw["sound"].items()}
    return Play(_position(f"{where}.from", raw["from"]), _position(f"{where}.to", raw["to"]), speed, **parts)


def _time(where: str, value) -> float:
    """Seconds from `27:40.84`, `2:04.9`, `1:02:05`, or a number (YAML reads an unquoted `2:04.9` as 124.9)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+(:\d{1,2})*(\.\d+)?", value.strip()):
        text = value.strip()
        sign = -1.0 if text.startswith("-") else 1.0
        seconds = 0.0
        for part in text.lstrip("+-").split(":"):
            seconds = seconds * 60 + float(part)
        return sign * seconds
    raise SceneError(f"{where}: {value!r} is not a time (27:40.84, 2:04.9 or seconds)")


def _font(where: str, spec) -> str:
    try:
        font_files(str(spec))
    except SceneError as error:
        raise SceneError(f"{where}: {error}") from None
    return str(spec)


def _split_rows(where: str, rows) -> tuple[Split, ...]:
    """A splits panel's splits: each one's `wr` the record's time there, `boss` the monster drawn beside it."""
    if not isinstance(rows, list) or not rows:
        raise SceneError(f"{where}: a list of splits ({', '.join(SPLIT_KEYS)})")
    splits, wr_before = [], 0.0
    for i, row in enumerate(rows):
        rw = f"{where}[{i}]"
        _keys(rw, row, SPLIT_KEYS, ("name", "level", "wr"))
        level = row["level"]
        if level != "zelda":
            level = _int(f"{rw}.level", level, 1)
            if level > 9:
                raise SceneError(f"{rw}.level: {level} is not a level 1-9 or zelda")
        wr = _time(f"{rw}.wr", row["wr"])
        if wr <= wr_before:
            raise SceneError(f"{rw}.wr: {row['wr']} is not after the split before it")
        boss = row.get("boss")
        if boss is not None and boss not in MONSTERS:
            raise SceneError(f"{rw}.boss: {boss!r} is not one of {', '.join(MONSTERS)}")
        splits.append(Split(str(row["name"]), None if level == "zelda" else level, wr, boss))
        wr_before = wr
    return tuple(splits)


def moment(value, where: str) -> runs.Position | float:
    """When something is in a scene, written one way wherever it is (a cue's `@`, a panel's `from` and `until`,
    view.py's and render.py's --range): a time from the scene's start, as seconds: `1:30`, `1:30.5` (M:SS.fff), `90s`,
    `1.5s`, a scene frame `5400f` (the scene's own, 60 a second, not the game's), a bare number of seconds; or a place
    in the run the scene follows (`scene_frame`), as a `runs.Position`: a room (`ox77`, `3x5b`), its nth entry
    (`3x5b#2`), frames or seconds after or before it (`ox77#2+100`, `3x4d-10`, `4x31+0.5s`)."""
    bad = (f"{where}: {value!r} is neither a time from the scene's start (1:30, 1:30.5, 90s, 5400f) nor a place in "
           f"the run (ox77, 3x5b#2, ox77#2+100, 3x4d-10)")
    if isinstance(value, bool):
        raise SceneError(bad)
    if isinstance(value, (int, float)):
        if value < 0:
            raise SceneError(bad)
        return float(value)
    text = str(value).strip()
    if match := CLOCK.match(text):
        minutes, seconds, fraction = match.groups()
        return int(minutes) * 60 + int(seconds) + (int(fraction.ljust(3, "0")) / 1000 if fraction else 0.0)
    if match := DURATION.match(text):
        number, unit = match.groups()
        if unit == "f" and "." in number:
            raise SceneError(f"{where}: {value!r}: frames are a whole number")
        return int(number) / FPS if unit == "f" else float(number)
    if re.match(r"^[0-9a-z]x[0-9a-f]", text, re.IGNORECASE):
        return _position(where, text)  # a place, or what is wrong with it
    raise SceneError(bad)


def _frames(at: runs.Position | float) -> runs.Position | int:
    """A moment (`moment`) with its time as scene frames."""
    return at if isinstance(at, runs.Position) else round(at * FPS)


def _panel(where: str, name: str, raw) -> Panel:
    _keys(where, raw, PANEL_KEYS, ("content", "follow", "x", "y", "width"))
    content = raw["content"]
    if content not in PANEL_CONTENTS:
        raise SceneError(f"{where}.content: {content!r} is not one of {', '.join(PANEL_CONTENTS)}")
    if content == "controller" and "height" in raw:
        raise SceneError(f"{where}.height: a controller is as tall as its width makes it")
    if content != "controller" and "height" not in raw:
        raise SceneError(f"{where}: a {content} panel needs its height")
    if "danger" in raw and content != "controller":
        raise SceneError(f"{where}.danger: only a controller shows the danger")
    for key in ("title", "subtitle", "splits"):
        if key in raw and content != "splits":
            raise SceneError(f"{where}.{key}: only a splits panel takes {key}")
    if content == "splits" and "splits" not in raw:
        raise SceneError(f"{where}: a splits panel needs its splits")
    return Panel(
        name=name, content=content, follow=str(raw["follow"]),
        x=_int(f"{where}.x", raw["x"]), y=_int(f"{where}.y", raw["y"]), width=_int(f"{where}.width", raw["width"], 1),
        height=_int(f"{where}.height", raw["height"], 1) if "height" in raw else None,
        scale=_number(f"{where}.scale", raw.get("scale", 1), positive=True),
        z=_int(f"{where}.z", raw.get("z", 0)), detail=_int(f"{where}.detail", raw.get("detail", 1), 1),
        font=_font(f"{where}.font", raw.get("font", "game")), title=str(raw.get("title", "")),
        subtitle=str(raw.get("subtitle", "")),
        splits=_split_rows(f"{where}.splits", raw["splits"]) if "splits" in raw else (),
        start=_frames(moment(raw["from"], f"{where}.from")) if "from" in raw else None,
        end=_frames(moment(raw["until"], f"{where}.until")) if "until" in raw else None,
        danger=_bool(f"{where}.danger", raw.get("danger", False)))


def _background_song(raw) -> BackgroundSong | None:
    if raw is None:
        return None
    _keys("background-song", raw, ("song", "volume", "loop"), ("song",))
    if raw["song"] not in SONGS:
        raise SceneError(f"background-song.song: {raw['song']!r} is not one of {', '.join(SONGS)}")
    return BackgroundSong(raw["song"], _number("background-song.volume", raw.get("volume", 1), unit=True),
                          _bool("background-song.loop", raw.get("loop", True)))


def _definition(data, name: str, path: str, definition: str) -> Spec:
    _keys("the scene", data, ("background-song", "canvases", "cameras", "panels", "shots"), ("cameras", "shots"))
    background_song = _background_song(data.get("background-song"))
    canvases: dict[str, list[Item]] = {}
    for cname, items in (data.get("canvases") or {}).items():
        where = f"canvases.{cname}"
        if cname in BUILTIN_CANVASES:
            raise SceneError(f"{where}: {cname} is a built-in canvas; give yours another name")
        if not isinstance(items, list) or not items:
            raise SceneError(f"{where}: expected a list of items (- canvas: NAME or - replay: PATH)")
        canvases[cname] = [_item(f"{where}[{i}]", item) for i, item in enumerate(items)]
    known_canvases = BUILTIN_CANVASES | set(canvases)
    named: dict[str, tuple[str, int]] = {}
    for cname, items in canvases.items():
        for i, item in enumerate(items):
            if item.canvas is not None and item.canvas not in known_canvases:
                raise SceneError(f"canvases.{cname}[{i}].canvas: no canvas {item.canvas!r}")
            for key in ("x", "y"):
                _check_length(f"canvases.{cname}[{i}].{key}", getattr(item, key), known_canvases)
            if item.name is not None:
                if item.name in named:
                    raise SceneError(f"canvases.{cname}[{i}].name: {item.name} names another replay too")
                named[item.name] = (cname, i)
    _no_cycles(canvases)

    cameras: dict[str, CameraSpec] = {}
    raw_cameras = data["cameras"]
    if not isinstance(raw_cameras, dict) or not raw_cameras:
        raise SceneError("cameras: expected a mapping of cameras")
    for cam, raw in raw_cameras.items():
        where = f"cameras.{cam}"
        if cam in known_canvases:
            raise SceneError(f"{where}: {cam} is the name of a canvas; give the camera another name")
        if cam in named:
            raise SceneError(f"{where}: {cam} is the name of a replay; give the camera another name")
        if isinstance(raw, dict) and "follow" in raw:
            cameras[cam] = _following_camera(where, cam, raw, canvases, named)
            continue
        _keys(where, raw, ("canvas", "size", "fit", "zoom", "start", "moves"), ("canvas",))
        if raw["canvas"] not in known_canvases:
            raise SceneError(f"{where}.canvas: no canvas {raw['canvas']!r}")
        size = raw.get("size", list(SCREEN))
        if not (isinstance(size, list) and len(size) == 2):
            raise SceneError(f"{where}.size: expected [width, height]")
        size = (_int(f"{where}.size", size[0], 1), _int(f"{where}.size", size[1], 1))
        if ("fit" in raw) == ("zoom" in raw):
            raise SceneError(f"{where}: give exactly one of fit ({', '.join(FITS)}) and zoom")
        fit = raw.get("fit")
        if fit is not None and fit not in FITS:
            raise SceneError(f"{where}.fit: {fit!r} is not one of {', '.join(FITS)}")
        zoom = _number(f"{where}.zoom", raw["zoom"], positive=True) if "zoom" in raw else None
        start = _anchor(f"{where}.start", raw.get("start", "top-left"))
        moves = []
        for i, move in enumerate(raw.get("moves") or []):
            mw = f"{where}.moves[{i}]"
            if isinstance(move, dict) and "hold" in move:
                _keys(mw, move, ("hold",))
                moves.append(Move("hold", frames=duration(move["hold"], f"{mw}.hold")))
                continue
            _keys(mw, move, ("pan", "speed", "over"), ("pan",))
            if ("speed" in move) == ("over" in move):
                raise SceneError(f"{mw}: a pan takes exactly one of speed and over")
            moves.append(Move(
                "pan", anchor=_anchor(f"{mw}.pan", move["pan"]),
                speed=_number(f"{mw}.speed", move["speed"], positive=True) if "speed" in move else None,
                frames=duration(move["over"], f"{mw}.over") if "over" in move else None))
        for anchor in (start, *(m.anchor for m in moves if m.kind == "pan")):
            for length in anchor.lengths() if isinstance(anchor, Edges) else []:
                _check_length(f"{where}: an anchor", length, known_canvases)
        cameras[cam] = CameraSpec(cam, str(raw["canvas"]), size, fit, zoom, start, tuple(moves))

    panels = []
    raw_panels = data.get("panels") or {}
    if not isinstance(raw_panels, dict):
        raise SceneError("panels: expected a mapping of panels")
    for pname, raw in raw_panels.items():
        panel = _panel(f"panels.{pname}", str(pname), raw)
        followed = cameras.get(panel.follow)
        if (followed is None or followed.follow is None) and panel.follow not in named:
            raise SceneError(f"panels.{pname}.follow: {panel.follow!r} is neither a camera following a run nor a "
                             f"named replay")
        panels.append(panel)

    raw_shots = data["shots"]
    if not isinstance(raw_shots, dict) or not raw_shots:
        raise SceneError("shots: expected a mapping of shots, played in the order written")
    shots = []
    for sname, raw in raw_shots.items():
        where = f"shots.{sname}"
        _keys(where, raw, ("show", "for", "until"), ("show",))
        show = raw["show"]
        placements = []
        for i, placed in enumerate(show if isinstance(show, list) else [show]):
            pw = f"{where}.show[{i}]"
            if isinstance(placed, str):
                placed = {"camera": placed}
            _keys(pw, placed, ("camera", "x", "y", "z"), ("camera",))
            if placed["camera"] not in cameras:
                raise SceneError(f"{pw}: no camera {placed['camera']!r}; cameras: {', '.join(cameras)}")
            placements.append(Placement(str(placed["camera"]), _int(f"{pw}.x", placed.get("x", 0)),
                                        _int(f"{pw}.y", placed.get("y", 0)), _int(f"{pw}.z", placed.get("z", 0))))
        if not placements:
            raise SceneError(f"{where}.show: no camera")
        if "for" not in raw and "until" not in raw:
            raise SceneError(f"shot {sname} needs for: or until: (until: <camera>.done ends it with the camera's "
                             f"moves)")
        frames = duration(raw["for"], f"{where}.for") if "for" in raw else None
        until = raw.get("until", [])
        until = tuple(str(c) for c in (until if isinstance(until, list) else [until]))
        shown = {p.camera for p in placements}
        for condition in until:
            _check_condition(f"{where}.until", condition, shown, known_canvases)
        shots.append(Shot(str(sname), tuple(placements), frames, until))
    return Spec(name, path, canvases, cameras, shots, [], definition, background_song, panels)


def _following_camera(where: str, cam: str, raw: dict, canvases: dict[str, list[Item]],
                      named: dict[str, tuple[str, int]]) -> CameraSpec:
    """A camera following Link through a named replay on its canvas, and through those its jumps go to."""
    _keys(where, raw, ("canvas", "size", "zoom", "follow", "jumps"), ("canvas", "follow"))
    canvas = str(raw["canvas"])
    size = raw.get("size", list(SCREEN))
    if not (isinstance(size, list) and len(size) == 2):
        raise SceneError(f"{where}.size: expected [width, height]")
    size = (_int(f"{where}.size", size[0], 1), _int(f"{where}.size", size[1], 1))
    zoom = _number(f"{where}.zoom", raw.get("zoom", 1), positive=True)

    def followed(key: str, item_name) -> str:
        item_name = str(item_name)
        if item_name not in named:
            raise SceneError(f"{where}.{key}: no replay named {item_name!r}")
        cname, i = named[item_name]
        if cname != canvas:
            raise SceneError(f"{where}.{key}: {item_name} is on {cname}, not on the camera's canvas {canvas}")
        item = canvases[cname][i]
        if item.mode not in IN_THE_WORLD:
            raise SceneError(f"{where}.{key}: {item_name} is {item.mode}; a camera follows a replay in the world "
                             f"({' or '.join(IN_THE_WORLD)})")
        if not all(isinstance(v, (int, float)) for v in (item.x, item.y)):
            raise SceneError(f"{where}.{key}: {item_name}'s x and y are numbers when a camera follows it")
        return item_name

    follow = followed("follow", raw["follow"])
    jumps = []
    raw_jumps = raw.get("jumps") or []
    if not isinstance(raw_jumps, list):
        raise SceneError(f"{where}.jumps: a list of jumps (- at: 3x5c, to: NAME)")
    seen = {follow}
    for i, jump in enumerate(raw_jumps):
        jw = f"{where}.jumps[{i}]"
        _keys(jw, jump, ("at", "to", "over", "zoom-out"), ("at", "to"))
        to = followed(f"jumps[{i}].to", jump["to"])
        if to in seen:
            raise SceneError(f"{jw}.to: the camera has followed {to} already")
        seen.add(to)
        over = duration(jump.get("over", 2), f"{jw}.over")
        if over < 2:
            raise SceneError(f"{jw}.over: a jump takes 2 frames or more")
        zoom_out = _number(f"{jw}.zoom-out", jump.get("zoom-out", 0.5), positive=True)
        if zoom_out > 1:
            raise SceneError(f"{jw}.zoom-out: {zoom_out} zooms in; a jump zooms out to 1 or less of the zoom")
        jumps.append(runs.Jump(_position(f"{jw}.at", jump["at"]), to, over, zoom_out))
    return CameraSpec(cam, canvas, size, None, zoom, "top-left", (), follow, tuple(jumps))


def _no_cycles(canvases: dict[str, list[Item]]):
    """No canvas holds itself, nor is placed by its own size (through the canvases it holds or measures; a left or
    top is 0 and measures nothing)."""
    def visit(name: str, trail: tuple[str, ...]):
        if name in trail:
            raise SceneError(f"canvases.{trail[0]}: holds or measures itself ({' -> '.join((*trail, name))})")
        for item in canvases.get(name, []):
            lengths = [item.x, item.y]
            measured = [n for length in lengths for n, prop in _named(length) if prop not in ("left", "top")]
            for other in ([item.canvas] if item.canvas is not None else []) + measured:
                visit(other, (*trail, name))

    for name in canvases:
        visit(name, ())


def _check_condition(where: str, condition: str, cameras: set[str], canvases: frozenset[str] | set[str]):
    tokens = condition.split()
    if len(tokens) == 1:
        name, _, prop = tokens[0].partition(".")
        if prop == "done" and name in cameras:
            return
        raise SceneError(f"{where}: {condition!r}: a single condition is <camera>.done of a camera the shot shows")
    comparisons = [i for i, t in enumerate(tokens) if t in COMPARISONS]
    if len(comparisons) != 1:
        raise SceneError(f"{where}: {condition!r}: expected <sum> <comparison> <sum> with one of "
                         f"{' '.join(COMPARISONS)}, spaces around each")
    at = comparisons[0]
    for side in (tokens[:at], tokens[at + 1:]):
        if not side or len(side) % 2 == 0:
            raise SceneError(f"{where}: {condition!r}: a side is terms joined by ' + ' or ' - '")
        for i, token in enumerate(side):
            if i % 2 == 1:
                if token not in ("+", "-"):
                    raise SceneError(f"{where}: {condition!r}: {token!r} is not + or -")
                continue
            match = TERM.match(token)
            if not match:
                raise SceneError(f"{where}: {condition!r}: {token!r} is not a number or name.property")
            number, name, prop = match.groups()
            if number is not None:
                continue
            if name in cameras:
                if prop not in CAMERA_PROPERTIES or prop == "done":
                    raise SceneError(f"{where}: {condition!r}: a camera has {', '.join(CAMERA_PROPERTIES[:-1])}")
            elif name in canvases:
                if prop not in CANVAS_PROPERTIES:
                    raise SceneError(f"{where}: {condition!r}: a canvas has {', '.join(CANVAS_PROPERTIES)}")
            else:
                raise SceneError(f"{where}: {condition!r}: {name} is not a camera this shot shows nor a canvas")


def _script(script: str, path: str, first_line: int) -> list[Cue]:
    """The script's cues: each `@` line a moment (`moment`) and optionally its recording, its text the lines under it;
    in order (two cues at times are checked here, a place's when `timed_cues` resolves it)."""
    cues: list[Cue] = []
    current: tuple[float | runs.Position, int, str | None] | None = None
    text: list[str] = []

    def close():
        if current is None:
            return
        at, line, file = current
        if not text:
            raise SceneError(f"{path}:{line}: the cue has no text")
        place = at if isinstance(at, runs.Position) else None
        cue = Cue(None if place else at, " ".join(text), line, file, place)
        if cues and cue.seconds is not None and cues[-1].seconds is not None and cue.seconds <= cues[-1].seconds:
            raise SceneError(f"{path}:{line}: the cue is not after the one before ({cues[-1].stamp})")
        cues.append(cue)

    for offset, raw in enumerate(script.splitlines()):
        line_no = first_line + 1 + offset
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@"):
            match = CUE.match(line)
            try:
                at = moment(match.group(1), "@") if match else None
            except SceneError as error:
                at, why = None, str(error)
            else:
                why = ""
            if at is None:
                raise SceneError(f"{path}:{line_no}: {line!r} is not a cue line (@1:30, @1:30.5, @5400f, a place in "
                                 f"the run: @ox77, @3x5b#2, @ox77#2+100; then optionally [recording])"
                                 + (f": {why}" if why else ""))
            close()
            file = match.group(2)
            current, text = (at, line_no, file.strip() if file else None), []
            continue
        if current is None:
            raise SceneError(f"{path}:{line_no}: script text before the first cue (@0:00)")
        text.append(line)
    close()
    return cues


# --- resolving -----------------------------------------------------------------------------------------------------


def camera_path(camera: CameraSpec, canvas_sizes: dict[str, tuple[int, int]]) -> list[tuple[float, float, float]]:
    """(x, y, zoom) for each of the camera's own frames: its start, then each move (`canvas_sizes`: every canvas's,
    for anchors that measure them)."""
    view_w, view_h = camera.size
    canvas_w, canvas_h = canvas_sizes[camera.canvas]
    if camera.fit == "height":
        zoom = view_h / canvas_h
    elif camera.fit == "width":
        zoom = view_w / canvas_w
    elif camera.fit == "all":
        zoom = min(view_w / canvas_w, view_h / canvas_h)
    else:
        zoom = camera.zoom
    vw, vh = view_w / zoom, view_h / zoom

    def place(anchor, x: float, y: float) -> tuple[float, float]:
        if isinstance(anchor, Edges):
            at = {k: resolve(v, canvas_sizes) for k, v in vars(anchor).items() if v is not None}
            x = at["left"] if "left" in at else at["right"] - vw if "right" in at else x
            y = at["top"] if "top" in at else at["bottom"] - vh if "bottom" in at else y
            return x, y
        if anchor == "center":
            return (canvas_w - vw) / 2, (canvas_h - vh) / 2
        for part in anchor.split("-"):
            if part == "left":
                x = 0.0
            elif part == "right":
                x = canvas_w - vw
            elif part == "top":
                y = 0.0
            elif part == "bottom":
                y = canvas_h - vh
        return x, y

    x, y = place(camera.start, 0.0, 0.0)
    path = [(x, y, zoom)]
    for move in camera.moves:
        if move.kind == "hold":
            path.extend([(x, y, zoom)] * move.frames)
            continue
        tx, ty = place(move.anchor, x, y)
        if move.frames is not None:
            n = move.frames
        else:
            n = round(math.hypot(tx - x, ty - y) / move.speed * FPS) + 1
        if n < 2:
            path.append((tx, ty, zoom))
        else:
            # The first frame of the move is where the camera is (already in the path), the last exactly the end.
            path.extend((x + (tx - x) * i / (n - 1), y + (ty - y) * i / (n - 1), zoom) for i in range(1, n))
        x, y = tx, ty
    return path


@dataclass(frozen=True)
class Placed:
    camera: str
    x: float
    y: float
    zoom: float


def _value(token: str, state: dict[str, tuple[Placed, CameraSpec]], canvas_sizes: dict[str, tuple[int, int]]):
    number, name, prop = TERM.match(token).groups()
    if number is not None:
        return float(number)
    if name in state:
        placed, spec = state[name]
        w, h = spec.size[0] / placed.zoom, spec.size[1] / placed.zoom
        return {"left": placed.x, "x": placed.x, "top": placed.y, "y": placed.y, "width": w, "height": h,
                "right": placed.x + w, "bottom": placed.y + h, "zoom": placed.zoom}[prop]
    if prop in ("left", "top"):
        return 0.0
    w, h = canvas_sizes[name]
    return {"width": float(w), "height": float(h), "right": float(w), "bottom": float(h)}[prop]


def _sum(tokens: list[str], state, canvas_sizes) -> float:
    total = _value(tokens[0], state, canvas_sizes)
    for op, term in zip(tokens[1::2], tokens[2::2]):
        total += _value(term, state, canvas_sizes) * (1 if op == "+" else -1)
    return total


def timeline(spec: Spec, canvas_sizes: dict[str, tuple[int, int]],
             follows: dict[str, list[tuple[float, float, float]]] | None = None) -> list[list[list[Placed]]]:
    """For each shot, for each of its frames, where each camera it shows is (in `show` order). A camera following a
    run is where `follows` has it on the scene's frame (its path from the scene's start, wherever the shot begins);
    an `until` waits up to 10 minutes, or as long as a camera it waits for follows its runs."""
    follows = follows or {}
    out = []
    begin = 0
    for shot in spec.shots:
        paths = {}
        for p in shot.show:
            if spec.cameras[p.camera].follow is not None:
                path = follows[p.camera]
                paths[p.camera] = path[begin:] or path[-1:]
            else:
                paths[p.camera] = camera_path(spec.cameras[p.camera], canvas_sizes)
        limit = max([UNTIL_LIMIT] + [len(paths[c]) for c in paths if spec.cameras[c].follow is not None])
        conditions = [c.split() for c in shot.until]
        first_sign: dict[int, float] = {}
        frames: list[list[Placed]] = []
        f = 0
        while True:
            state = {}
            placed = []
            for p in shot.show:
                path = paths[p.camera]
                x, y, zoom = path[min(f, len(path) - 1)]
                state[p.camera] = (Placed(p.camera, x, y, zoom), spec.cameras[p.camera])
                placed.append(state[p.camera][0])
            frames.append(placed)
            if shot.frames is not None and len(frames) >= shot.frames:
                break
            if conditions:
                # Every condition each frame (no short cut), so each `=` knows its side from the first frame on.
                held = [_holds(i, c, f, state, paths, canvas_sizes, first_sign) for i, c in enumerate(conditions)]
                if all(held):
                    break
            f += 1
            if shot.frames is None and f >= limit:
                raise SceneError(f"{spec.path}: shot {shot.name}: until is not reached within 10 minutes")
        out.append(frames)
        begin += len(frames)
    return out


def _holds(index: int, tokens: list[str], f: int, state, paths, canvas_sizes, first_sign: dict[int, float]) -> bool:
    if len(tokens) == 1:
        camera = tokens[0].partition(".")[0]
        return f >= len(paths[camera]) - 1
    at = next(i for i, t in enumerate(tokens) if t in COMPARISONS)
    difference = _sum(tokens[:at], state, canvas_sizes) - _sum(tokens[at + 1:], state, canvas_sizes)
    op = tokens[at]
    if op == "=":
        if abs(difference) <= EPSILON:
            return True
        start = first_sign.setdefault(index, difference)
        return (start < 0) != (difference < 0)
    return {"<": difference < -EPSILON, "<=": difference <= EPSILON, ">": difference > EPSILON,
            ">=": difference >= -EPSILON}[op]


def picture_key(spec: Spec, scale: float) -> str:
    """What the picture depends on: the definition and the scale (the script does not change a frame)."""
    return hashlib.sha1(f"{spec.definition}|{scale}".encode()).hexdigest()


# --- building ------------------------------------------------------------------------------------------------------


@dataclass
class Scene:
    """A scene ready to render. Its stages are made in threads of their own (`build`); each frame's views name the
    canvas of their stage, and rendering a frame waits only for the stages it shows."""
    spec: Spec
    width: int
    height: int
    stages: dict  # canvas name -> concurrent.futures.Future of its trivideo.Stage
    frames: list[list[tuple]] = field(repr=False)
    shots: list[tuple[int, str]]  # each shot's first frame and name

    def shot_at(self, frame: int) -> str:
        name = self.shots[0][1] if self.shots else ""
        for first, shot in self.shots:
            if first > frame:
                break
            name = shot
        return name

    def stage(self, canvas: str):
        """The stage of `canvas`, waiting until it is made (raising what making it raised)."""
        return self.stages[canvas].result()


# A replay item's area when nothing else on its canvas gives the canvas a size (an exploded replay's: its map's, the
# built-in canvas of that name, or the world).
REPLAY_SIZES = {"follow-room": None, "follow-link": None, "explode": None, "as-played": (256, 240)}
PANEL_Z = 1_000_000  # panels' z on the screen: over every camera


def _drawn(mode: str) -> str:
    """How `trivideo.replay` draws a replay item of `mode`: both ways of following it draw its play area in the
    world (`overlay`)."""
    return "overlay" if mode in IN_THE_WORLD else mode


@dataclass
class Planned:
    """A replay item on the scene's clock: the replay frame each of its frames shows (`frames`, its skips left out,
    its stretches played faster, to its `until`), its sound's parts on each (`mixes`), the speed each is played at
    (`speeds`: a stretch's, else 1), the scene frame it enters at (`begin`); `drawn` when it is drawn on them (an
    `until`, a stretch or a later entry; else it is opened as it always is, on the same frames); `level`, its sound's
    level each scene frame while a camera follows it (the camera on it or not: `runs.Following.loudness`), None when
    no camera does."""
    frames: list[int]
    mixes: list[int]
    speeds: list[float]
    begin: int
    drawn: bool
    level: list[float] | None = None


@dataclass
class Schedule:
    """What a scene's runs do on its clock: each planned or followed replay item's plan (by canvas and index), each
    following camera's following, each panel's replay item (canvas, index), the replay frame it shows on each scene
    frame, the scene frames it shows from and until (None: the end), and the speed its run plays at on each scene
    frame; to a horizon (`horizon`), the replay items that start past it (`beyond`: not drawn, not heard)."""
    items: dict[tuple[str, int], Planned]
    follows: dict[str, runs.Following]
    panels: dict[str, tuple[tuple[str, int], list[int], int, int | None, list[float]]]
    beyond: set[tuple[str, int]] = field(default_factory=set)


_SCHEDULES: dict[str, Schedule] = {}
_SCHEDULING = threading.Lock()


def schedule(spec: Spec, horizon: int | None = None) -> Schedule:
    """The scene's schedule (`Schedule`), worked out once for its definition and `horizon` (it opens the replays it
    plans and reads their indexes); to a horizon, the replay frame its replays are read to (`video_render::horizon`:
    a range that ends at a place in the run needs nothing past it), places past it never reached: an item starting
    there is left out, an `until`, a stretch's end or a panel's `until` there is the run's end, a jump there and those
    after it are not made."""
    key = hashlib.sha1(f"{spec.path}|{spec.definition}|{horizon}".encode()).hexdigest()
    with _SCHEDULING:
        if key not in _SCHEDULES:
            _SCHEDULES[key] = _schedule(spec, horizon)
        return _SCHEDULES[key]


_ENTRIES: dict[tuple[str, int | None], list[tuple[int, int, int]]] = {}


def _entries(item: Item, horizon: int | None = None) -> list[tuple[int, int, int]]:
    """The rooms a replay item's run comes into (`trivideo.room_entries`) to `horizon`, read once."""
    import trivideo  # noqa: PLC0415

    key = (item.replay, horizon)
    if key not in _ENTRIES:
        _ENTRIES[key] = trivideo.room_entries(REPO / item.replay, horizon)
    return _ENTRIES[key]


def _run_frame(spec_path: str, where: str, item: Item, at: runs.Position | int, horizon: int | None = None) -> int:
    """The replay frame of a place in a replay item's run."""
    try:
        return runs.replay_frame(at, _entries(item, horizon))
    except runs.RunError as error:
        raise SceneError(f"{spec_path}: {where}: {error}") from None


def _reach(spec_path: str, where: str, item: Item, at: runs.Position | int, horizon: int | None) -> int | None:
    """The replay frame of a place in a replay item's run; to a horizon, None for a place the run does not come to
    before it."""
    try:
        return runs.replay_frame(at, _entries(item, horizon))
    except runs.RunError as error:
        if horizon is not None:
            return None
        raise SceneError(f"{spec_path}: {where}: {error}") from None


def _schedule(spec: Spec, horizon: int | None) -> Schedule:
    import trivideo  # noqa: PLC0415

    def reach(where: str, item: Item, at) -> int | None:
        return _reach(spec.path, where, item, at, horizon)

    named = {item.name: (c, i) for c, items in spec.canvases.items() for i, item in enumerate(items) if item.name}
    following = [cam for cam in spec.cameras.values() if cam.follow is not None]
    jumped = {jump.to: cam.name for cam in following for jump in cam.jumps}
    wanted = ({cam.follow for cam in following} | set(jumped) | {p.follow for p in spec.panels if p.follow in named})
    plans: dict[tuple[str, int], Planned] = {}
    beyond: set[tuple[str, int]] = set()
    for cname, items in spec.canvases.items():
        for i, item in enumerate(items):
            if item.replay is None or item.mode == "explode":
                continue
            where = item.name or f"canvases.{cname}[{i}]"
            if isinstance(item.start, runs.Position) and reach(f"{where}.start", item, item.start) is None:
                beyond.add((cname, i))
                continue
            if item.until is None and not item.play and item.name not in wanted:
                continue
            opened, _ = open_replay(spec.path, item, horizon=horizon)
            end = None if item.until is None else reach(f"{where}.until", item, item.until)
            windows = []
            for k, p in enumerate(item.play):
                start = reach(f"{where}.play[{k}].from", item, p.start)
                if start is not None:
                    stop = reach(f"{where}.play[{k}].to", item, p.end)
                    windows.append(runs.Window(start, horizon if stop is None else stop, p.speed, p.mix(item.sound)))
            frames, mixes = runs.plan(opened.frames(), end, windows, (item.sound or GameSound()).mix)
            if not frames:
                raise SceneError(f"{spec.path}: {where}: it stops ({item.until}) before it starts")
            speeds = [next((w.speed for w in windows if w.start <= f < w.end), 1.0) for f in frames]
            plans[(cname, i)] = Planned(frames, mixes, speeds, 0, item.until is not None or bool(item.play))

    def item_of(name: str) -> Item:
        cname, i = named[name]
        return spec.canvases[cname][i]

    def places(name: str) -> list[tuple[float, float]]:
        """Where a camera following a run centres on each of its frames, in the canvas: the room's middle
        (`follow-room`), Link (`follow-link`)."""
        item = item_of(name)
        opened = trivideo.replay(REPO / item.replay, _drawn(item.mode), frames=plans[named[name]].frames,
                                 horizon=horizon)
        path = trivideo.room_path(opened) if item.mode == "follow-room" else trivideo.follow_path(opened)
        return [(item.x + x * item.scale, item.y + y * item.scale) for x, y in
                runs.filled([path.at(t) for t in range(len(path))])]

    follows: dict[str, runs.Following] = {}
    for cam in following:
        if cam.follow in jumped:
            raise SceneError(f"{spec.path}: cameras.{cam.name}.follow: {cam.follow} is a run camera "
                             f"{jumped[cam.follow]} jumps to; it enters at the jump")
        if named[cam.follow] not in plans:
            raise SceneError(f"{spec.path}: cameras.{cam.name}.follow: {cam.follow} starts past the horizon "
                             f"(replay frame {horizon})")
        # To a horizon, the jumps it reaches: each one's place before it, to a run that starts before it.
        jumps = []
        for jump in cam.jumps:
            if horizon is not None and (named[jump.to] not in plans
                                        or reach(f"cameras.{cam.name}", item_of(cam.follow), jump.at) is None):
                break
            jumps.append(jump)
        names = [cam.follow, *(jump.to for jump in jumps)]
        first = runs.Run(cam.follow, 0, plans[named[cam.follow]].frames, [])
        entries = {name: _entries(item_of(name), horizon) for name in names}
        try:
            starts = runs.jump_frames(first, jumps, entries, {name: plans[named[name]].frames for name in names})
        except runs.RunError as error:
            raise SceneError(f"{spec.path}: cameras.{cam.name}: {error}") from None
        for jump, start in zip(jumps, starts):
            plan = plans[named[jump.to]]
            plan.begin, plan.drawn = start, True
        run_list = [runs.Run(name, plans[named[name]].begin, plans[named[name]].frames, places(name))
                    for name in names]
        follow = follows[cam.name] = runs.following(cam.size, cam.zoom, run_list, jumps, starts)
        # Each run heard while the camera is on it, the loudest a camera makes it where several follow it.
        for i, name in enumerate(names):
            plan, level = plans[named[name]], follow.loudness(i)
            plan.level = level if plan.level is None else [max(a, b) for a, b in zip(plan.level, level)]

    panels = {}
    for panel in spec.panels:
        where = f"panels.{panel.name}"
        if panel.follow in follows:
            follow = follows[panel.follow]
            files = {item_of(run.name).replay for run in follow.runs}
            if len(files) > 1:
                raise SceneError(f"{spec.path}: {where}.follow: a panel shows one replay's run; camera "
                                 f"{panel.follow} follows {len(files)} replays")
            ref = named[follow.runs[0].name]
            frames = runs.shown_frames(follow, len(follow.path))
            speeds = runs.shown_values(follow, len(follow.path),
                                       {run.name: plans[named[run.name]].speeds for run in follow.runs})
        elif named[panel.follow] in beyond:
            continue  # its run starts past the horizon: nothing to show
        else:
            ref = named[panel.follow]
            plan = plans[ref]
            at = [min(max(f - plan.begin, 0), len(plan.frames) - 1) for f in range(plan.begin + len(plan.frames))]
            frames = [plan.frames[i] for i in at]
            speeds = [plan.speeds[i] for i in at]
        item = spec.canvases[ref[0]][ref[1]]

        def when(key: str, at) -> int | None:
            if at is None or not isinstance(at, runs.Position):
                return at
            replay = reach(f"{where}.{key}", item, at)
            f = None if replay is None else runs.first_frame(frames, replay)
            if f is None and horizon is None:
                raise SceneError(f"{spec.path}: {where}.{key}: the run it follows never comes to {at}")
            return f

        start, end = when("from", panel.start), when("until", panel.end)
        if panel.start is not None and start is None:
            continue  # it shows from past the horizon
        panels[panel.name] = (ref, frames, start or 0, end, speeds)
    return Schedule(plans, follows, panels, beyond)


def _followed(spec: Spec, where: str, at) -> tuple[CameraSpec, dict[str, Item]]:
    """The camera a place in the run is found by (the scene's one following a run) and the replay items by name."""
    following = [cam for cam in spec.cameras.values() if cam.follow is not None]
    if len(following) != 1:
        raise SceneError(f"{spec.path}: {where}: {at} is a place in the run a camera follows; the scene has "
                         f"{len(following)} cameras following runs")
    return following[0], {item.name: item for items in spec.canvases.values() for item in items if item.name}


def scene_frame(spec: Spec, at: runs.Position | float, where: str, horizon: int | None = None) -> int | None:
    """The scene frame of a moment (`moment`): a time's (seconds from the scene's start); a place's, the first frame
    the scene shows it on: the run the scene's camera follows (it must have one) showing the place's replay frame or
    a later one (a place inside a stretch played faster: the first frame past it). To a horizon (`schedule`), None
    for a place past it."""
    if not isinstance(at, runs.Position):
        return round(at * FPS)
    cam, items = _followed(spec, where, at)
    follow = schedule(spec, horizon).follows[cam.name]
    files = {items[run.name].replay for run in follow.runs}
    if len(files) > 1:
        raise SceneError(f"{spec.path}: {where}: {at}: camera {cam.name} follows {len(files)} replays; a place is in "
                         f"one replay's run")
    replay = _reach(spec.path, where, items[follow.runs[0].name], at, horizon)
    f = None if replay is None else runs.first_frame(runs.shown_frames(follow, len(follow.path)), replay)
    if f is None and horizon is None:
        raise SceneError(f"{spec.path}: {where}: the run camera {cam.name} follows is never shown at {at}")
    return f


# Replay frames a range's horizon starts at while it grows to find its end place (a minute), and is read past the
# place (10 s: a stretch played faster or frames left out there).
FIRST_HORIZON = 3600
HORIZON_MARGIN = 600


def _horizon(spec: Spec, place: runs.Position) -> int | None:
    """The horizon a range ending at `place` reads its replay to: the place's replay frame and a margin; found by
    reading the run's rooms a minute in, then twice as far each time, until it comes to the place (None: the end)."""
    import trivideo  # noqa: PLC0415

    cam, items = _followed(spec, "--range", place)
    item = items[cam.follow]
    frames = trivideo.replay_frames(REPO / item.replay)
    reach = FIRST_HORIZON
    while reach < frames:
        try:
            at = runs.replay_frame(place, _entries(item, reach))
        except runs.RunError:
            reach *= 2
            continue
        return at + HORIZON_MARGIN if at + HORIZON_MARGIN < frames else None
    _run_frame(spec.path, "--range", item, place)  # the place in the whole run, or what is wrong with it
    return None


def _cut_inside(spec: Spec, horizon: int, last: int) -> bool:
    """Whether a run the scene draws stops at `horizon` before scene frame `last`: read to it, it would stand still
    where it should play."""
    sched = schedule(spec, horizon)
    for cname, items in spec.canvases.items():
        for i, item in enumerate(items):
            if item.replay is None or item.mode == "explode" or (cname, i) in sched.beyond:
                continue
            if item.until is not None and _reach(spec.path, "until", item, item.until, horizon) is not None:
                continue  # it stops of itself before the horizon
            plan = sched.items.get((cname, i))
            shown = (len(plan.frames) + plan.begin if plan
                     else len(open_replay(spec.path, item, horizon=horizon)[0].frames()))
            if shown < last:
                return True
    return False


def span(spec: Spec, start: str, end: str) -> tuple[int, int, int | None]:
    """The scene frames from moment `start` up to moment `end`, not included (view.py's and render.py's --range: two
    rooms, `ox77 3x5b#2`, or any moments), and the horizon the scene's replays are read to for them (`schedule`): a
    range ending at a place in the run needs its replay only a little past it (`_horizon`; twice as far while a run
    the scene draws would stop inside the range), one ending at a time all of it (None)."""
    import trivideo  # noqa: PLC0415

    a, b = moment(start, "--range"), moment(end, "--range")
    horizon = _horizon(spec, b) if isinstance(b, runs.Position) else None
    while True:
        first = scene_frame(spec, a, "--range", horizon)
        last = scene_frame(spec, b, "--range", horizon)
        if horizon is None or (last is not None and first is not None and not _cut_inside(spec, horizon, last)):
            break
        cam, items = _followed(spec, "--range", b)
        horizon *= 2
        if horizon >= trivideo.replay_frames(REPO / items[cam.follow].replay):
            horizon = None
    if last <= first:
        raise SceneError(f"--range {start} {end}: {end} (frame {last}) is not after {start} (frame {first})")
    return first, last, horizon


def timed_cues(spec: Spec, horizon: int | None = None) -> list[Cue]:
    """The script's cues with their times: a place's resolved (`scene_frame`; to a horizon, a cue at a place past it
    left out); in order, or an error naming the cue that is not after the one before."""
    out: list[Cue] = []
    for cue in spec.cues:
        if cue.place is not None:
            f = scene_frame(spec, cue.place, f"line {cue.line}", horizon)
            if f is None:
                continue
            cue = replace(cue, seconds=f / FPS)
        if out and cue.seconds <= out[-1].seconds:
            raise SceneError(f"{spec.path}:{cue.line}: the cue {cue.stamp} is not after the one before "
                             f"({out[-1].stamp})")
        out.append(cue)
    return out


def open_replay(spec_path: str, item: Item, plan: Planned | None = None, horizon: int | None = None):
    """A replay item's render (an explosion's canvas), and the replay frame its frame 0 is (an explosion's: 0); with a
    `plan` that draws it, on the plan's frames from its entry; its passes over the replay (its index, moments, HUD)
    to `horizon` (`schedule`)."""
    import trivideo  # noqa: PLC0415  (the pure part above reads files without the module's ROM)

    if plan is not None and plan.drawn:
        return trivideo.replay(REPO / item.replay, _drawn(item.mode), highlights=item.highlights is not None,
                               frames=plan.frames, delay=plan.begin, horizon=horizon), plan.frames[0]
    start = item.start
    if start == GAME_START:
        start = trivideo.game_started(REPO / item.replay)
    elif isinstance(start, runs.Position):
        start = _run_frame(spec_path, "start", item, start, horizon)
    if item.mode == "explode":
        start = 0 if start == FIRST_DRAWN else start
        return trivideo.explode(REPO / item.replay, scrolls=item.scrolls, caves=item.caves,
                                curtains=item.curtains, blank_screens=item.blank_screens, start=start,
                                map=item.map, hold=item.hold)[0], start
    skips = dict(skip_menus=not item.menus, skip_scrolls=not item.scrolls)
    opened = trivideo.replay(REPO / item.replay, _drawn(item.mode), start=0 if start == FIRST_DRAWN else start,
                             highlights=item.highlights is not None, horizon=horizon, **skips)
    if start != FIRST_DRAWN:
        return opened, start
    first = opened.first_drawn(0)
    if first is None:
        raise SceneError(f"{spec_path}: replay {item.replay} never draws anything as {item.mode}")
    start = opened.replay_frame(first)
    return opened.reopen(_drawn(item.mode), start=start, **skips), start


def game_sound(spec_path: str, item: Item, plan: Planned | None = None, horizon: int | None = None):
    """A replay item's own sound (`item.sound`'s parts of it, at its volume, or its plan's stretches') on the frames it
    shows, from the scene's frame 0 (silent until it enters), at its plan's level while a camera follows it: 48 kHz
    mono float samples (full scale 1), 800 a frame. Made once (one pass over the replay) and kept."""
    import numpy as np  # noqa: PLC0415

    import trivideo  # noqa: PLC0415

    sound = item.sound
    if plan is None or not plan.drawn:
        opened, _ = open_replay(spec_path, item, horizon=horizon)
        pcm = trivideo.replay_sound(opened, music=sound.music, effects=sound.effects,
                                    heart_beep=sound.low_health_beep)
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) * (sound.volume / 32767)
    else:
        opened = trivideo.replay(REPO / item.replay, _drawn(item.mode), frames=plan.frames, horizon=horizon)
        varies = any(m != plan.mixes[0] for m in plan.mixes)
        pcm = trivideo.replay_sound(opened, music=sound.music, effects=sound.effects,
                                    heart_beep=sound.low_health_beep, mixes=bytes(plan.mixes) if varies else None)
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) * (sound.volume / 32767)
        samples = np.concatenate([np.zeros(plan.begin * 800, dtype=np.float32), samples])
    if plan is not None and plan.level is not None:
        # The level between frames eased sample by sample (no step a frame), held past the camera's end.
        at = np.arange(len(samples), dtype=np.float64) / 800
        samples = samples * np.interp(at, np.arange(len(plan.level)), plan.level).astype(np.float32)
    return samples


def build(spec: Spec, scale: float = 1.0, reuse: dict | None = None, horizon: int | None = None) -> Scene:
    """The scene's frames resolved at once (which camera sees what, where, at `scale` of 1920 x 1080; its runs'
    schedule, `schedule`, to `horizon`), and every canvas a shot shows and every panel made, with its stage, in a
    thread of its own (a replay item's canvas plays the replay to its first drawn frame): rendering starts at once and
    each frame waits only for the stages it shows. `reuse`: stages already made, by canvas name (futures, as
    `Scene.stages` holds them), taken instead of making them (a lane's: `trivideo.movie`)."""
    import concurrent.futures  # noqa: PLC0415

    import trivideo  # noqa: PLC0415  (the pure part above reads files without the module's ROM)
    from trivideo import network  # noqa: PLC0415

    sched = schedule(spec, horizon)

    made: dict[str, trivideo.Canvas] = {}
    locks: dict[str, threading.Lock] = {}
    guard = threading.Lock()

    def canvas(name: str) -> trivideo.Canvas:
        """A canvas made once, whichever thread asks first (the others wait for it)."""
        with guard:
            lock = locks.setdefault(name, threading.Lock())
        with lock:
            if name not in made:
                made[name] = make(name)
            return made[name]

    def make(name: str) -> trivideo.Canvas:
        if name in BUILTIN_CANVASES:
            return trivideo.canvas(name)
        width, height = sizes[name]
        built = trivideo.Canvas.empty(f"{spec.name}/{name}", width, height)
        seen: dict[str, int] = {}
        for i, item in enumerate(spec.canvases[name]):
            if (name, i) in sched.beyond:
                continue  # it starts past the horizon
            if item.canvas is not None:
                content, base = canvas(item.canvas), item.canvas
            elif item.monster is not None:
                content, base = monster(item), f"monster-{item.monster}"
            elif item.weights is not None:
                content, base = weights(item), "weights"
            else:
                content = open_replay(spec.path, item, sched.items.get((name, i)), horizon)[0]
                base = f"replay-{Path(item.replay).stem}"
            seen[base] = seen.get(base, 0) + 1
            item_name = base if seen[base] == 1 else f"{base}-{seen[base]}"
            built.add(item_name, content, *place(item), item.z, item.scale)
            if item.dim or item.transparency or item.animation_speed != 1:
                built.set(item_name, dim=item.dim, transparency=item.transparency,
                          animation_speed=item.animation_speed)
            if item.highlights is not None:
                # What the run was after, lit over it (the render finds it as it draws each frame).
                lit = f"{item_name}-highlights"
                built.add(lit, trivideo.highlights(content, item.highlights), *place(item), item.z, item.scale)
                if item.dim or item.transparency:
                    built.set(lit, dim=item.dim, transparency=item.transparency)
            if item.hold_rooms:
                # The rooms it has left, as it left them: one z under it, over what is under it.
                held = f"{item_name}-held"
                built.add(held, trivideo.held_rooms(content), *place(item), item.z - 1, item.scale)
                if item.dim or item.transparency:
                    built.set(held, dim=item.dim, transparency=item.transparency)
            if item.attention:
                # The network's attention over it, in the stretches of its run named (`until` past the horizon or
                # none: to the end).
                windows = []
                for k, w in enumerate(item.attention):
                    start = _reach(spec.path, f"attention[{k}].from", item, w.start, horizon)
                    end = None if w.end is None else _reach(spec.path, f"attention[{k}].until", item, w.end, horizon)
                    if start is not None:
                        windows.append((w.show, start, 2 ** 32 - 1 if end is None else end))
                capture = network.capture(REPO / item.replay)
                seen_name = f"{item_name}-attention"
                built.add(seen_name, trivideo.attention(content, capture, windows), *place(item), item.z, item.scale)
        return built

    def panel_canvas(panel: Panel) -> trivideo.Canvas:
        """A panel's content: a canvas its size in screen pixels, its frame t the scene's frame t."""
        (cname, i), shown, _, _, speeds = sched.panels[panel.name]
        run = trivideo.replay(REPO / spec.canvases[cname][i].replay, "as-played", horizon=horizon)
        if panel.content == "controller":
            return trivideo.controller(run, panel.width, panel.detail, frames=shown, danger=panel.danger,
                                       font=font_files(panel.font)[0])
        if panel.content == "network":
            capture = network.capture(REPO / spec.canvases[cname][i].replay)
            return trivideo.network_chart(run, capture, panel.width, panel.height, frames=shown,
                                          font=font_files(panel.font)[0])
        if panel.content == "splits":
            regular, bold = font_files(panel.font)
            rows = [(r.name, r.level, r.wr, r.boss) for r in panel.splits]
            return trivideo.splits_panel(run, rows, panel.width, panel.height, panel.detail, regular, bold,
                                         panel.title, panel.subtitle, frames=shown)
        if panel.content == "speed":
            return trivideo.speed_badge(speeds, panel.width, panel.height, panel.detail, font_files(panel.font)[0])
        if panel.content == "hud":
            return trivideo.hud(run, panel.width, panel.height, frames=shown, font=font_files(panel.font)[0])
        return trivideo.room_names(run, canonical_room_names(), panel.width, panel.height, panel.detail,
                                   font_files(panel.font)[0], frames=shown)

    def panel_size(panel: Panel) -> tuple[int, int]:
        if panel.height is not None:
            return panel.width, panel.height
        aspect = trivideo.CONTROLLER_DANGER_ASPECT if panel.danger else trivideo.CONTROLLER_ASPECT
        return panel.width, max(1, math.floor(panel.width * aspect + 0.5))

    class Sizes(dict):
        """Every canvas's size, each worked out when first asked for."""

        def __missing__(self, name: str) -> tuple[int, int]:
            self[name] = size(name)
            return self[name]

    sizes = Sizes()

    def place(item: Item) -> tuple[int, int]:
        return round(resolve(item.x, sizes)), round(resolve(item.y, sizes))

    monsters: dict[tuple, trivideo.Canvas] = {}

    def monster(item: Item) -> trivideo.Canvas:
        """A monster's canvas, made once for each monster and room."""
        key = (item.monster, item.monster_room)
        with guard:
            if key not in monsters:
                level, room = item.monster_room
                monsters[key] = trivideo.monster(item.monster, level, room)
            return monsters[key]

    flights: dict[tuple, trivideo.Canvas] = {}

    def weights(item: Item) -> trivideo.Canvas:
        """The flight over the weights of the network that plays `item.weights`, made once."""
        key = (item.weights, item.flight)
        with guard:
            if key not in flights:
                width, height, start, frames = item.flight
                plane = network.weights(REPO / item.weights)
                flights[key] = trivideo.network_flight(plane, width, height, frames, start)
            return flights[key]

    def size(name: str) -> tuple[int, int]:
        """A canvas's size, known before it is made: a canvas is as big as the canvases on it (a replay draws over
        them, wherever it goes), or as its replays' area when it holds nothing else."""
        if name in BUILTIN_CANVASES:
            c = canvas(name)
            return c.width, c.height
        items = spec.canvases[name]
        boxes = [(place(i), sizes[i.canvas], i.scale) for i in items if i.canvas is not None]
        boxes += [(place(i), (monster(i).width, monster(i).height), i.scale) for i in items if i.monster is not None]
        boxes += [(place(i), i.flight[:2], i.scale) for i in items if i.weights is not None]
        if not boxes:
            boxes = [(place(i), REPLAY_SIZES[i.mode] or (sizes[i.map] if i.map != "world"
                                                          else tuple(trivideo.WORLD_SIZE)), i.scale)
                     for i in items if i.replay is not None]
        return (max(x + w * s for (x, _), (w, _), s in boxes), max(y + h * s for (_, y), (_, h), s in boxes))

    used = []
    for shot in spec.shots:
        for p in shot.show:
            name = spec.cameras[p.camera].canvas
            if name not in used:
                used.append(name)
    for name in [*used, *spec.canvases]:
        sizes[name]  # noqa: B018  (every size worked out here, before the stages' threads read them)
    for camera in spec.cameras.values():
        for anchor in (camera.start, *(m.anchor for m in camera.moves if m.kind == "pan")):
            for length in anchor.lengths() if isinstance(anchor, Edges) else []:
                for name, _ in _named(length):
                    sizes[name]  # noqa: B018
    reuse = reuse or {}
    panel_stages = {f"panel:{p.name}": p for p in spec.panels if p.name in sched.panels}
    making = [name for name in [*used, *panel_stages] if name not in reuse]
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(making)), thread_name_prefix="stage")
    stages = {name: reuse[name] if name in reuse else pool.submit(lambda n=name: canvas(n).stage()) for name in used}
    for name, panel in panel_stages.items():
        stages[name] = reuse[name] if name in reuse else pool.submit(lambda p=panel: panel_canvas(p).stage())
    pool.shutdown(wait=False)

    width, height = round(SCREEN[0] * scale), round(SCREEN[1] * scale)
    frames: list[list[tuple]] = []
    shots = []
    follows = {name: following.path for name, following in sched.follows.items()}
    for shot, shot_frames in zip(spec.shots, timeline(spec, sizes, follows)):
        shots.append((len(frames), shot.name))
        for placed in shot_frames:
            f = len(frames)
            views = []
            for p, state in zip(shot.show, placed):
                cam = spec.cameras[p.camera]
                views.append((cam.canvas, state.x, state.y, state.zoom * scale,
                              round(cam.size[0] * scale), round(cam.size[1] * scale), f,
                              round(p.x * scale), round(p.y * scale), p.z))
            frames.append(views)
    # The panels over every camera, on the screen where they are, while they are shown.
    for name, panel in panel_stages.items():
        _, _, start, end, _ = sched.panels[panel.name]
        pw, ph = panel_size(panel)
        zoom = panel.scale * scale
        view = (name, 0, 0, zoom, round(pw * zoom), round(ph * zoom))
        for f in range(start, len(frames) if end is None else min(end, len(frames))):
            frames[f].append((*view, f, round(panel.x * scale), round(panel.y * scale), PANEL_Z + panel.z))
    return Scene(spec, width, height, stages, frames, shots)


def render(scene: Scene, first: int = 0, count: int | None = None, progress=None, cancelled=None) -> list[bytes]:
    """Frames `first` .. `first + count` as RGB bytes, rendered in batches: a batch whose stages are made goes first
    (a shot over a replay still loading waits while the others render), the frames handed back in order. Stops early
    when `cancelled()`, with the frames rendered from `first` on without a gap."""
    import concurrent.futures  # noqa: PLC0415

    from trivideo import _video  # noqa: PLC0415

    end = len(scene.frames) if count is None else min(len(scene.frames), first + count)
    pending = [(a, min(end, a + RENDER_BATCH)) for a in range(first, end, RENDER_BATCH)]
    pending = [(a, b, {v[0] for views in scene.frames[a:b] for v in views}) for a, b in pending]
    rendered: dict[int, list[bytes]] = {}
    done = 0
    while pending:
        if cancelled is not None and cancelled():
            break
        ready = next((i for i, (_, _, names) in enumerate(pending) if all(scene.stages[n].done() for n in names)),
                     None)
        if ready is None:
            # Only the stages still being made: one already made would end the wait at once.
            waiting = {scene.stages[n] for _, _, names in pending for n in names if not scene.stages[n].done()}
            concurrent.futures.wait(waiting, timeout=0.5, return_when=concurrent.futures.FIRST_COMPLETED)
            if progress is not None:
                progress(done, end - first)  # again: the caller may say what the stages are waiting for
            continue
        a, b, _ = pending.pop(ready)
        batch = [[(scene.stage(v[0])._inner, *v[1:]) for v in views] for views in scene.frames[a:b]]
        rendered[a] = _video.render_frames(scene.width, scene.height, batch)
        done += b - a
        if progress is not None:
            progress(done, end - first)
    out: list[bytes] = []
    for start in range(first, end, RENDER_BATCH):
        if start not in rendered:
            break
        out.extend(rendered[start])
    return out

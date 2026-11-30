"""Scenes (video/DESIGN.md "Scenes"): a `.scene` file read into a spec, its shots resolved to the cameras on the
screen frame by frame, and the frames rendered.

A scene file is YAML (background-song, canvases, cameras, shots) up to a line `---`, then the script as plain prose:
`@M:SS` (or `@M:SS.fff`, optionally followed by `[path/to/recording.wav]`) starts a cue, the lines under it are its
text."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

SCREEN = (1920, 1080)
FPS = 60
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
REPLAY_MODES = ("overlay", "as-played", "explode")
FIRST_DRAWN = "first-drawn"
# A replay item started on its game's first frame past the title and the file menu (`skip-title-screen: true`).
GAME_START = "game-start"

DURATION = re.compile(r"^(\d+(?:\.\d+)?)(s|f)$")
CUE = re.compile(r"^@(\d+):([0-5]\d)(?:\.(\d{1,3}))?(?:\s+\[([^\]]+)\])?$")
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
    checkout) drawn `mode` from replay frame `start` (`first-drawn`: the first frame that draws anything; `game-start`,
    `skip-title-screen: true`: the first frame past the title and the file menu, just after Start begins the game),
    with or without its menuing and room scrolls. A replay plays on the scene's clock: its frame t is the scene's frame
    t.
    `explode`: every room of `map` it plays in at once, each looping its own frames (`trivideo.explode`), never
    menuing; `caves: false` leaves the caves out, `curtains: false` the curtains (a level's, from the black of the
    level loading to the room open; the end of a level's and the ending's closing), `blank-screens: true` keeps the
    blank screens of going into or out of a cave or cellar; `hold` (frames: under, to) holds a short room's last
    frame. `controller` on an as-played replay: its NES pad beside it (`Controller`), its buttons lit frame for frame;
    `splits` a speedrun's splits panel beside it (`Splits`); `room-names` each named room's name over it as Link comes
    in (`RoomNames`). A monster (`monster`, a name of MONSTERS) is drawn as the game draws it, animating, in `level`'s
    `room`, else in the first room the game spawns it in (`level`'s own rooms first, for its palette). `x` and `y` are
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
    mode: str = "overlay"
    menus: bool = True
    scrolls: bool = True
    caves: bool = True
    curtains: bool = True
    blank_screens: bool = False
    map: str = "world"
    hold: tuple[int, int] | None = None
    start: int | str = FIRST_DRAWN
    controller: "Controller | None" = None
    splits: "Splits | None" = None
    room_names: "RoomNames | None" = None
    highlights: int | None = None  # the detail an as-played replay's highlights are drawn at, None: none
    sound: "GameSound | None" = None  # the game's own sound on the replay's frames, None: silent
    monster: str | None = None
    monster_room: tuple[int | None, int | None] = (None, None)  # a monster's level and room


@dataclass(frozen=True)
class Controller:
    """A replay's NES pad: its top-left at `x`, `y` from the replay's (in the replay's own pixels), `width` of them
    wide, drawn `detail` times finer (sharp where the game is scaled up that much)."""
    x: "Length"
    y: "Length"
    width: int = 96
    detail: int = 6


@dataclass(frozen=True)
class GameSound:
    """What a replay sounded like as it was played, on the frames it shows (frames left out leave their sound out):
    the songs (`music`), the sound effects (`effects`) and among them the low-hearts beep (`low_health_beep`), each
    on or off, at `volume`."""
    music: bool = True
    effects: bool = True
    low_health_beep: bool = True
    volume: float = 1.0


@dataclass(frozen=True)
class Split:
    """One split: its name, level (None: Zelda), the world record's time there (seconds), its boss (a name of
    MONSTERS) or None."""
    name: str
    level: int | None
    wr: float
    boss: str | None = None


@dataclass(frozen=True)
class Splits:
    """A speedrun's splits panel (`trivideo.splits_panel`) beside a replay: its top-left at `x`, `y` from the replay's
    (in its pixels), `width` x `height` of them, drawn `detail` times finer, in `font` (`font_files`)."""
    x: "Length"
    y: "Length"
    width: int
    height: int
    splits: tuple[Split, ...]
    detail: int = 6
    font: str = "game"
    title: str = "The Legend of Zelda"
    subtitle: str = ""


@dataclass(frozen=True)
class RoomNames:
    """The canonical name of each room Link comes into (`canonical_room_names`), on a plate at `x`, `y` from the
    replay's top-left (in its pixels), `width` x `height` of them, drawn `detail` times finer, in `font`."""
    x: "Length" = 48
    y: "Length" = 214
    width: int = 160
    height: int = 16
    detail: int = 6
    font: str = "game"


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
    name: str
    canvas: str
    size: tuple[int, int]
    fit: str | None
    zoom: float | None
    start: object
    moves: tuple[Move, ...]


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
    seconds: float
    text: str
    line: int
    file: str | None = None

    @property
    def stamp(self) -> str:
        minutes, seconds = divmod(self.seconds, 60)
        whole = f"@{int(minutes)}:{int(seconds):02d}"
        fraction = round((seconds - int(seconds)) * 1000)
        return whole + (f".{fraction:03d}" if fraction else "")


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
REPLAY_ITEM_KEYS = ("replay", "mode", "menus", "scrolls", *EXPLODE_ONLY_KEYS, "controller", "splits", "room-names",
                    "highlights", "start", "skip-title-screen", "sound", *ITEM_KEYS)
GAME_SOUND_KEYS = ("music", "effects", "low-health-beep", "volume")
CONTROLLER_KEYS = ("x", "y", "width", "detail")
SPLITS_KEYS = ("x", "y", "width", "height", "detail", "font", "title", "subtitle", "splits")
SPLIT_KEYS = ("name", "level", "wr", "boss")
ROOM_NAMES_KEYS = ("x", "y", "width", "height", "detail", "font")
MAPS = ("world", "overworld", "dungeons")


def _item(where: str, item) -> Item:
    if not isinstance(item, dict) or sum(k in item for k in ("canvas", "replay", "monster")) != 1:
        raise SceneError(f"{where}: an item is - canvas: NAME, - replay: PATH or - monster: NAME")
    placed = dict(
        x=_length(f"{where}.x", item.get("x", 0)),
        y=_length(f"{where}.y", item.get("y", 0)),
        z=_int(f"{where}.z", item.get("z", 0)),
        scale=_int(f"{where}.scale", item.get("scale", 1), 1),
        dim=_number(f"{where}.dim", item.get("dim", 0), unit=True),
        transparency=_number(f"{where}.transparency", item.get("transparency", 0), unit=True))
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
    mode = item.get("mode", "overlay")
    if mode not in REPLAY_MODES:
        raise SceneError(f"{where}.mode: {mode!r} is not one of {', '.join(REPLAY_MODES)}")
    if mode == "explode" and "menus" in item:
        raise SceneError(f"{where}.menus: an exploded replay never shows the menuing")
    for key in EXPLODE_ONLY_KEYS:
        if key in item and mode != "explode":
            raise SceneError(f"{where}.{key}: only an exploded replay (mode: explode) takes {key}")
    pad = None
    if "controller" in item:
        cw = f"{where}.controller"
        _keys(cw, item["controller"], CONTROLLER_KEYS, ("x", "y"))
        raw = item["controller"]
        pad = Controller(x=_length(f"{cw}.x", raw["x"]), y=_length(f"{cw}.y", raw["y"]),
                         width=_int(f"{cw}.width", raw.get("width", 96), 1),
                         detail=_int(f"{cw}.detail", raw.get("detail", 6), 1))
    for key in ("controller", "splits", "room-names"):
        if key in item and mode != "as-played":
            raise SceneError(f"{where}.{key}: only a replay drawn as-played (the whole screen, frame for frame) "
                             "takes it")
    splits = _splits(f"{where}.splits", item["splits"]) if "splits" in item else None
    names = _room_names(f"{where}.room-names", item["room-names"]) if "room-names" in item else None
    sound = None
    if "sound" in item:
        sw = f"{where}.sound"
        if mode == "explode":
            raise SceneError(f"{sw}: an exploded replay plays many moments at once; it has no one sound")
        _keys(sw, item["sound"], GAME_SOUND_KEYS)
        raw = item["sound"]
        sound = GameSound(music=_bool(f"{sw}.music", raw.get("music", True)),
                          effects=_bool(f"{sw}.effects", raw.get("effects", True)),
                          low_health_beep=_bool(f"{sw}.low-health-beep", raw.get("low-health-beep", True)),
                          volume=_number(f"{sw}.volume", raw.get("volume", 1), unit=True))
        if sound.low_health_beep and not sound.effects:
            raise SceneError(f"{sw}.low-health-beep: the beep is one of the effects; it needs effects: true")
    highlights = None
    if "highlights" in item:
        hw = f"{where}.highlights"
        if mode != "as-played":
            raise SceneError(f"{hw}: only a replay drawn as-played shows what it was after")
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
        start = _int(f"{where}.start", start, 0)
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
    return Item(replay=str(item["replay"]), mode=mode, menus=menus,
                scrolls=_bool(f"{where}.scrolls", item.get("scrolls", True)),
                caves=_bool(f"{where}.caves", item.get("caves", True)),
                curtains=_bool(f"{where}.curtains", item.get("curtains", True)),
                blank_screens=_bool(f"{where}.blank-screens", item.get("blank-screens", False)),
                map=world_map, hold=hold, start=start, controller=pad, splits=splits, room_names=names,
                highlights=highlights, sound=sound, **placed)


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


def _splits(where: str, raw) -> Splits:
    """A splits panel: each split's `wr` the record's time there, `boss` the monster drawn beside it."""
    _keys(where, raw, SPLITS_KEYS, ("x", "y", "width", "height", "splits"))
    rows = raw["splits"]
    if not isinstance(rows, list) or not rows:
        raise SceneError(f"{where}.splits: a list of splits ({', '.join(SPLIT_KEYS)})")
    splits, wr_before = [], 0.0
    for i, row in enumerate(rows):
        rw = f"{where}.splits[{i}]"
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
    return Splits(x=_length(f"{where}.x", raw["x"]), y=_length(f"{where}.y", raw["y"]),
                  width=_int(f"{where}.width", raw["width"], 1), height=_int(f"{where}.height", raw["height"], 1),
                  splits=tuple(splits), detail=_int(f"{where}.detail", raw.get("detail", 6), 1),
                  font=_font(f"{where}.font", raw.get("font", "game")),
                  title=str(raw.get("title", "The Legend of Zelda")), subtitle=str(raw.get("subtitle", "")))


def _room_names(where: str, raw) -> RoomNames | None:
    if raw is False:
        return None
    if raw is True:
        return RoomNames()
    _keys(where, raw, ROOM_NAMES_KEYS)
    d = RoomNames()
    return RoomNames(x=_length(f"{where}.x", raw.get("x", d.x)), y=_length(f"{where}.y", raw.get("y", d.y)),
                     width=_int(f"{where}.width", raw.get("width", d.width), 1),
                     height=_int(f"{where}.height", raw.get("height", d.height), 1),
                     detail=_int(f"{where}.detail", raw.get("detail", d.detail), 1),
                     font=_font(f"{where}.font", raw.get("font", d.font)))


def _background_song(raw) -> BackgroundSong | None:
    if raw is None:
        return None
    _keys("background-song", raw, ("song", "volume", "loop"), ("song",))
    if raw["song"] not in SONGS:
        raise SceneError(f"background-song.song: {raw['song']!r} is not one of {', '.join(SONGS)}")
    return BackgroundSong(raw["song"], _number("background-song.volume", raw.get("volume", 1), unit=True),
                          _bool("background-song.loop", raw.get("loop", True)))


def _definition(data, name: str, path: str, definition: str) -> Spec:
    _keys("the scene", data, ("background-song", "canvases", "cameras", "shots"), ("cameras", "shots"))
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
    for cname, items in canvases.items():
        for i, item in enumerate(items):
            if item.canvas is not None and item.canvas not in known_canvases:
                raise SceneError(f"canvases.{cname}[{i}].canvas: no canvas {item.canvas!r}")
            for key in ("x", "y"):
                _check_length(f"canvases.{cname}[{i}].{key}", getattr(item, key), known_canvases)
                for label, attachment in _attachments(item):
                    _check_length(f"canvases.{cname}[{i}].{label}.{key}", getattr(attachment, key), known_canvases)
    _no_cycles(canvases)

    cameras: dict[str, CameraSpec] = {}
    raw_cameras = data["cameras"]
    if not isinstance(raw_cameras, dict) or not raw_cameras:
        raise SceneError("cameras: expected a mapping of cameras")
    for cam, raw in raw_cameras.items():
        where = f"cameras.{cam}"
        if cam in known_canvases:
            raise SceneError(f"{where}: {cam} is the name of a canvas; give the camera another name")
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
    return Spec(name, path, canvases, cameras, shots, [], definition, background_song)


def _attachments(item: Item) -> list[tuple[str, object]]:
    """What a replay item carries that is placed by x and y: (its key, it)."""
    return [(label, a) for label, a in (("controller", item.controller), ("splits", item.splits),
                                        ("room-names", item.room_names)) if a is not None]


def _no_cycles(canvases: dict[str, list[Item]]):
    """No canvas holds itself, nor is placed by its own size (through the canvases it holds or measures; a left or
    top is 0 and measures nothing)."""
    def visit(name: str, trail: tuple[str, ...]):
        if name in trail:
            raise SceneError(f"canvases.{trail[0]}: holds or measures itself ({' -> '.join((*trail, name))})")
        for item in canvases.get(name, []):
            lengths = [getattr(placed, key) for placed in (item, *(a for _, a in _attachments(item)))
                       for key in ("x", "y")]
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
    cues: list[Cue] = []
    current: tuple[float, int, str | None] | None = None
    text: list[str] = []

    def close():
        if current is None:
            return
        seconds, line, file = current
        if not text:
            raise SceneError(f"{path}:{line}: the cue has no text")
        if cues and seconds <= cues[-1].seconds:
            raise SceneError(f"{path}:{line}: the cue is not after the one before ({cues[-1].stamp})")
        cues.append(Cue(seconds, " ".join(text), line, file))

    for offset, raw in enumerate(script.splitlines()):
        line_no = first_line + 1 + offset
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@"):
            match = CUE.match(line)
            if not match:
                raise SceneError(f"{path}:{line_no}: {line!r} is not a cue line (@M:SS, @M:SS.fff, then optionally "
                                 f"[recording])")
            close()
            minutes, seconds, fraction, file = match.groups()
            at = int(minutes) * 60 + int(seconds) + (int(fraction.ljust(3, "0")) / 1000 if fraction else 0.0)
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


def timeline(spec: Spec, canvas_sizes: dict[str, tuple[int, int]]) -> list[list[list[Placed]]]:
    """For each shot, for each of its frames, where each camera it shows is (in `show` order)."""
    out = []
    for shot in spec.shots:
        paths = {p.camera: camera_path(spec.cameras[p.camera], canvas_sizes) for p in shot.show}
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
            if shot.frames is None and f >= UNTIL_LIMIT:
                raise SceneError(f"{spec.path}: shot {shot.name}: until is not reached within 10 minutes")
        out.append(frames)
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
REPLAY_SIZES = {"overlay": None, "explode": None, "as-played": (256, 240)}


def open_replay(spec_path: str, item: Item):
    """A replay item's render (an explosion's canvas), and the replay frame its frame 0 is (an explosion's: 0)."""
    import trivideo  # noqa: PLC0415  (the pure part above reads files without the module's ROM)

    start = item.start
    if start == GAME_START:
        start = trivideo.game_started(REPO / item.replay)
    if item.mode == "explode":
        start = 0 if start == FIRST_DRAWN else start
        return trivideo.explode(REPO / item.replay, scrolls=item.scrolls, caves=item.caves,
                                curtains=item.curtains, blank_screens=item.blank_screens, start=start,
                                map=item.map, hold=item.hold)[0], start
    skips = dict(skip_menus=not item.menus, skip_scrolls=not item.scrolls)
    opened = trivideo.replay(REPO / item.replay, item.mode, start=0 if start == FIRST_DRAWN else start,
                             highlights=item.highlights is not None, **skips)
    if start != FIRST_DRAWN:
        return opened, start
    first = opened.first_drawn(0)
    if first is None:
        raise SceneError(f"{spec_path}: replay {item.replay} never draws anything as {item.mode}")
    start = opened.replay_frame(first)
    return opened.reopen(item.mode, start=start, **skips), start


def game_sound(spec_path: str, item: Item):
    """A replay item's own sound (`item.sound`'s parts of it, at its volume) on the frames it shows, from the scene's
    frame 0: 48 kHz mono float samples (full scale 1), 800 a frame. Made once (one pass over the replay) and kept."""
    import numpy as np  # noqa: PLC0415

    import trivideo  # noqa: PLC0415

    sound = item.sound
    opened, _ = open_replay(spec_path, item)
    pcm = trivideo.replay_sound(opened, music=sound.music, effects=sound.effects,
                                heart_beep=sound.low_health_beep)
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) * (sound.volume / 32767)


def build(spec: Spec, scale: float = 1.0, reuse: dict | None = None) -> Scene:
    """The scene's frames resolved at once (which camera sees what, where, at `scale` of 1920 x 1080), and every
    canvas a shot shows made, with its stage, in a thread of its own (a replay item's canvas plays the replay to its
    first drawn frame): rendering starts at once and each frame waits only for the stages it shows. `reuse`: stages
    already made, by canvas name (futures, as `Scene.stages` holds them), taken instead of making them (a lane's:
    `trivideo.movie`)."""
    import concurrent.futures  # noqa: PLC0415
    import threading  # noqa: PLC0415

    import trivideo  # noqa: PLC0415  (the pure part above reads files without the module's ROM)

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
        for item in spec.canvases[name]:
            if item.canvas is not None:
                content, base = canvas(item.canvas), item.canvas
            elif item.monster is not None:
                content, base = monster(item), f"monster-{item.monster}"
            else:
                content = open_replay(spec.path, item)[0]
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
            if item.controller is not None:
                # The pad the replay is played with, on the frames the replay shows (its menuing left out with it).
                c = item.controller
                pad = trivideo.controller(content, c.width, c.detail)
                built.add(f"{item_name}-controller", pad, *attached_place(item, c), item.z, item.scale)
            if item.splits is not None:
                s = item.splits
                regular, bold = font_files(s.font)
                rows = [(r.name, r.level, r.wr, r.boss) for r in s.splits]
                panel = trivideo.splits_panel(content, rows, s.width, s.height, s.detail, regular, bold, s.title,
                                              s.subtitle)
                built.add(f"{item_name}-splits", panel, *attached_place(item, s), item.z, item.scale)
            if item.room_names is not None:
                n = item.room_names
                plate = trivideo.room_names(content, canonical_room_names(), n.width, n.height, n.detail,
                                            font_files(n.font)[0])
                built.add(f"{item_name}-room-names", plate, *attached_place(item, n), item.z + 1, item.scale)
        return built

    class Sizes(dict):
        """Every canvas's size, each worked out when first asked for."""

        def __missing__(self, name: str) -> tuple[int, int]:
            self[name] = size(name)
            return self[name]

    sizes = Sizes()

    def place(item: Item) -> tuple[int, int]:
        return round(resolve(item.x, sizes)), round(resolve(item.y, sizes))

    def attached_place(item: Item, attached) -> tuple[int, int]:
        """Where a replay item's controller, splits or room names go: x, y from the replay's top-left, in its
        pixels."""
        x, y = place(item)
        return (x + round(resolve(attached.x, sizes)) * item.scale,
                y + round(resolve(attached.y, sizes)) * item.scale)

    def attached(item: Item) -> list[tuple[tuple[int, int], tuple[int, int], int]]:
        """The boxes of a replay item's controller, splits and room names: (place, size, scale)."""
        boxes = []
        if item.controller is not None:
            c = item.controller
            pad = (c.width, round(c.width * trivideo.CONTROLLER_ASPECT))
            boxes.append((attached_place(item, c), pad, item.scale))
        for a in (item.splits, item.room_names):
            if a is not None:
                boxes.append((attached_place(item, a), (a.width, a.height), item.scale))
        return boxes

    monsters: dict[tuple, trivideo.Canvas] = {}

    def monster(item: Item) -> trivideo.Canvas:
        """A monster's canvas, made once for each monster and room."""
        key = (item.monster, item.monster_room)
        with guard:
            if key not in monsters:
                level, room = item.monster_room
                monsters[key] = trivideo.monster(item.monster, level, room)
            return monsters[key]

    def size(name: str) -> tuple[int, int]:
        """A canvas's size, known before it is made: a canvas is as big as the canvases on it (a replay draws over
        them, wherever it goes), or as its replays' area when it holds nothing else; and what its replays carry
        (controllers, splits, room names)."""
        if name in BUILTIN_CANVASES:
            c = canvas(name)
            return c.width, c.height
        items = spec.canvases[name]
        boxes = [(place(i), sizes[i.canvas], i.scale) for i in items if i.canvas is not None]
        boxes += [(place(i), (monster(i).width, monster(i).height), i.scale) for i in items if i.monster is not None]
        if not boxes:
            boxes = [(place(i), REPLAY_SIZES[i.mode] or (sizes[i.map] if i.map != "world"
                                                          else tuple(trivideo.WORLD_SIZE)), i.scale)
                     for i in items if i.replay is not None]
        boxes += [box for i in items if i.replay is not None for box in attached(i)]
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
    making = [name for name in used if name not in reuse]
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(making)), thread_name_prefix="stage")
    stages = {name: reuse[name] if name in reuse else pool.submit(lambda n=name: canvas(n).stage()) for name in used}
    pool.shutdown(wait=False)

    width, height = round(SCREEN[0] * scale), round(SCREEN[1] * scale)
    frames: list[list[tuple]] = []
    shots = []
    for shot, shot_frames in zip(spec.shots, timeline(spec, sizes)):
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
    return Scene(spec, width, height, stages, frames, shots)


def memory_needed(scene: Scene) -> int:
    return len(scene.frames) * scene.width * scene.height * 3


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

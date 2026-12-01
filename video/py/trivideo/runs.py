"""Runs in a scene (video/DESIGN.md "Following a run"): where a replay is, by room (`3x4d`, `ox3d#2`, `4x71+30`), a
replay item's plan (where it starts, where it stops, the stretches it plays faster or with other sound) and a camera
that follows Link through runs, jumping from one to another (zooming out, across, and in on the other's Link). Pure:
the replays' rooms, frames and Link's places come in as data (`trivideo.room_entries`, `Replay.frames`,
`trivideo.follow_path`)."""

import math
import re
from dataclasses import dataclass

FPS = 60
ROOM_WIDTH, ROOM_HEIGHT = 256, 176  # a room's play area
POSITION = re.compile(r"^(o|[1-9])x([0-9a-f]{2})(?:#(\d+))?(?:\s*([+-])\s*(\d+(?:\.\d+)?)(s|f)?)?$", re.IGNORECASE)

# The parts of a game's sound, as one byte (trivideo.replay_sound's mixes).
MUSIC, EFFECTS, BEEP = 1, 2, 4


class RunError(ValueError):
    """A position the run never comes to, or a schedule that can't be kept."""


@dataclass(frozen=True)
class Position:
    """A moment of a run by room: its `nth` entry (1 the first) into `room` of `level` (0 the overworld), `offset`
    frames after it (before it when negative). Written `3x4d`, `ox3d#2`, `4x71+30`, `3x4d-10`, `4x31+0.5s`."""
    level: int
    room: int
    nth: int = 1
    offset: int = 0

    def __str__(self) -> str:
        text = f"{'o' if self.level == 0 else self.level}x{self.room:02x}"
        text += f"#{self.nth}" if self.nth != 1 else ""
        return text + (f"{self.offset:+d}" if self.offset else "")


def position(value) -> "Position | int":
    """A position from its text, or a replay frame (a whole number); RunError otherwise."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    match = POSITION.match(str(value).strip())
    if not match:
        hint = (" (0x is no level: ox for the overworld, 1x-9x a dungeon's)"
                if str(value).strip().lower().startswith("0x") else "")
        raise RunError(f"{value!r} is not a place in a run{hint}: a room (3x4d, ox3d), its nth entry (3x5c#2), frames "
                       f"or seconds before or after it (4x71+30, 3x4d-10, 4x31+0.5s), or a replay frame")
    level, room, nth, sign, amount, unit = match.groups()
    if nth is not None and int(nth) < 1:
        raise RunError(f"{value!r}: entries count from #1")
    offset = 0
    if amount is not None:
        if unit != "s" and "." in amount:
            raise RunError(f"{value!r}: frames are a whole number")
        offset = round(float(amount) * FPS) if unit == "s" else int(amount)
        offset = -offset if sign == "-" else offset
    return Position(0 if level.lower() == "o" else int(level), int(room, 16), int(nth or 1), offset)


def replay_frame(at: "Position | int", entries: list[tuple[int, int, int]]) -> int:
    """The replay frame of a position in a run whose room entries are `entries` ((frame, level, room), in order)."""
    if isinstance(at, int):
        return at
    frames = [f for f, level, room in entries if (level, room) == (at.level, at.room)]
    if len(frames) < at.nth:
        name = f"{'o' if at.level == 0 else at.level}x{at.room:02x}"
        times = {0: "never comes into", 1: "comes only once into"}.get(len(frames), f"comes {len(frames)} times into")
        raise RunError(f"{at}: the run {times} {name}")
    return max(0, frames[at.nth - 1] + at.offset)


@dataclass(frozen=True)
class Window:
    """Replay frames `start` to `end` (not included) played `speed` times as fast, with the sound's parts `mix` (None:
    the replay's own)."""
    start: int
    end: int
    speed: float = 1.0
    mix: int | None = None


def plan(base: list[int], end: int | None, windows: list[Window], mix: int) -> tuple[list[int], list[int]]:
    """A replay item's frames and the sound's parts on each: `base` (the replay frames it shows, its skips left out)
    up to replay frame `end` (not shown), a window's frames `speed` times as fast (every `speed`th of them; below 1
    each shown 1 / `speed` times on average: slow motion), each frame `mix`'s parts or its window's. The frames never
    go back; they repeat only in a slow window."""
    frames: list[int] = []
    mixes: list[int] = []
    i = 0.0
    while int(i) < len(base):
        f = base[int(i)]
        if end is not None and f >= end:
            break
        window = next((w for w in windows if w.start <= f < w.end), None)
        slow = window is not None and window.speed < 1
        if not frames or f > frames[-1] or (slow and f == frames[-1]):
            frames.append(f)
            mixes.append(mix if window is None or window.mix is None else window.mix)
        i += 1 if window is None else window.speed
    return frames, mixes


def first_at(frames: list[int], replay: int) -> int | None:
    """The first of `frames` (increasing) showing replay frame `replay` or later: its index; None past the last."""
    lo, hi = 0, len(frames)
    while lo < hi:
        mid = (lo + hi) // 2
        if frames[mid] < replay:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < len(frames) else None


def filled(path: list[tuple[float, float] | None]) -> list[tuple[float, float]]:
    """A follow path with its gaps (frames drawing nothing) held: each the last place before it, the first after it
    before any."""
    out: list[tuple[float, float] | None] = list(path)
    last = None
    for i, at in enumerate(out):
        if at is None:
            out[i] = last
        else:
            last = at
    first = next((at for at in out if at is not None), (0.0, 0.0))
    return [first if at is None else at for at in out]


@dataclass(frozen=True)
class Run:
    """A replay item as a camera or a panel follows it: the scene frame it enters at, the replay frame each of its
    frames shows, Link's place on each (in the canvas, filled: `filled`)."""
    name: str
    begin: int
    frames: list[int]
    link: list[tuple[float, float]]

    @property
    def end(self) -> int:
        """Its last scene frame."""
        return self.begin + len(self.frames) - 1

    def at(self, f: int) -> int:
        """Its frame at scene frame `f`, held at its first before it enters and at its last after it ends."""
        return min(max(f - self.begin, 0), len(self.frames) - 1)


@dataclass(frozen=True)
class Jump:
    """A camera leaving the run it follows for another (`to`), from the moment its run reaches `at`, over `frames`,
    zooming out to `zoom_out` of its zoom halfway."""
    at: "Position | int"
    to: str
    frames: int
    zoom_out: float


def jump_frames(first: Run, jumps: list[Jump], entries: dict[str, list[tuple[int, int, int]]],
                frames_of: dict[str, list[int]]) -> list[int]:
    """The scene frame each jump starts at: the frame the run being followed (`first`, then each jump's) first shows
    the jump's `at` (`entries`: each run's room entries; `frames_of`: each run's frames); the run jumped to enters
    there."""
    out = []
    current, begin, frames = first.name, first.begin, first.frames
    ready = 0
    for jump in jumps:
        try:
            target = replay_frame(jump.at, entries[current])
        except RunError as error:
            raise RunError(f"the jump at {jump.at}: {error}") from None
        i = first_at(frames, target)
        if i is None:
            raise RunError(f"the jump at {jump.at}: {current} stops before it (replay frame {target})")
        f = begin + i
        if f < ready:
            raise RunError(f"the jump at {jump.at} (frame {f}) starts before the jump before it ends (frame {ready})")
        out.append(f)
        current, begin, frames = jump.to, f, frames_of[jump.to]
        ready = f + jump.frames
    return out


def smooth(s: float) -> float:
    """0 to 1 eased in and out (smootherstep)."""
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (s * (s * 6 - 15) + 10)


@dataclass(frozen=True)
class Following:
    """A camera's following: for each scene frame from 0 to the end of its last run, its view's top-left and zoom,
    and whose run it shows (the run it is on; in a jump, the one it leaves until halfway); its jumps and the scene
    frames they start at."""
    path: list[tuple[float, float, float]]
    runs: list[Run]
    shown: list[int]  # each frame's index into `runs`
    jumps: list[Jump]
    starts: list[int]

    def loudness(self, i: int) -> list[float]:
        """The sound of its `i`th run, a level (0-1) each scene frame to the camera's end: full while the camera is
        on the run; through a jump the run left fading out as the camera zooms out (the jump's first half) and the
        run it goes to fading in as it zooms in (its second half), eased; silent before and after (the owner, Nov 30:
        "the old sound needs to be left behind")."""
        levels = []
        for f in range(len(self.path)):
            level = 1.0
            if i > 0:
                start, half = self.starts[i - 1], self.jumps[i - 1].frames / 2
                level = smooth((f - start - half) / half)
            if i + 1 < len(self.runs):
                start, half = self.starts[i], self.jumps[i].frames / 2
                level *= 1 - smooth((f - start) / half)
            levels.append(level)
        return levels


def following(size: tuple[int, int], zoom: float, runs: list[Run], jumps: list[Jump],
              starts: list[int]) -> Following:
    """A camera `size` pixels on the screen following Link through `runs` (the first, then each jump's; `starts` the
    scene frames the jumps start at): Link at its middle, `zoom` times the zoom that fits a room's play area (256 x
    176) exactly across its narrower way (the other way showing more); a jump eases from one Link to the other over
    its frames, the zoom dipping smoothly to `zoom_out` of it halfway. Ends at its last run's last frame."""
    width, height = size
    base = min(width / ROOM_WIDTH, height / ROOM_HEIGHT) * zoom
    path: list[tuple[float, float, float]] = []
    shown: list[int] = []
    on = 0  # the run followed (the one being left, in a jump)
    for f in range(runs[-1].end + 1):
        while on + 1 < len(runs) and f >= starts[on] + jumps[on].frames:
            on += 1
        run = runs[on]
        x, y = run.link[run.at(f)]
        z = base
        showing = on
        if on + 1 < len(runs) and f >= starts[on]:
            s = (f - starts[on]) / jumps[on].frames
            to = runs[on + 1]
            tx, ty = to.link[to.at(f)]
            e = smooth(s)
            x, y = x + (tx - x) * e, y + (ty - y) * e
            z = base * jumps[on].zoom_out ** (math.sin(math.pi * s) ** 2)
            showing = on + 1 if s >= 0.5 else on
        path.append((x - width / 2 / z, y - height / 2 / z, z))
        shown.append(showing)
    return Following(path, runs, shown, list(jumps), list(starts))


def shown_frames(follow: Following, frames: int) -> list[int]:
    """The replay frame a panel following the camera shows on each of the scene's first `frames` frames: its shown
    run's (held at the last after the camera's end)."""
    return shown_values(follow, frames, {run.name: run.frames for run in follow.runs})


def shown_values(follow: Following, frames: int, values: dict[str, list]) -> list:
    """What a panel following the camera shows of `values` (by run name, one a frame of the run) on each of the
    scene's first `frames` frames: its shown run's (held at the last after the camera's end)."""
    out = []
    for f in range(frames):
        run = follow.runs[follow.shown[min(f, len(follow.shown) - 1)]]
        out.append(values[run.name][run.at(f)])
    return out


def first_frame(frames: list[int], replay: int) -> int | None:
    """The first scene frame whose shown replay frame is `replay` or later (frames may go back at a jump)."""
    return next((f for f, shown in enumerate(frames) if shown >= replay), None)

"""A scene written as a movie file (video/DESIGN.md "Scenes", `video/render.py`): its frames rendered and encoded as
they come (`_video.render_movie`: chunks drawn by lanes, handed in order to ffmpeg, NVENC where it works), its sound
mixed as `view.py` plays it and muxed in, so a scene of any length is written with a bounded amount of memory."""

from __future__ import annotations

import concurrent.futures
import os
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from trivideo import _video, scenes, voice
from trivideo.sound import prepare_sound

MOVIES_DIR = Path(__file__).resolve().parents[2] / "movies"
FRAME_BYTES = voice.SAMPLES_PER_FRAME * 4  # of sound: 800 stereo 16-bit samples


class MovieError(RuntimeError):
    """A scene that parses but can't be written as asked (its narration missing, a start past its end)."""


@dataclass
class Movie:
    path: Path
    frames: int
    codec: str
    seconds: float  # the `_video.render_movie` call took (frames / seconds is the speed reported)
    report: list[str]  # the cues and what sounds, as view.py reports them
    warnings: list[str]


def movie_path(out_dir: Path, name: str, first: int, end: int, whole: bool) -> Path:
    """Where a scene's movie goes: `<name>.mp4`, a part of it `<name>.<first>-<end>.mp4` (never the whole's file)."""
    return out_dir / (f"{name}.mp4" if whole else f"{name}.{first}-{end}.mp4")


def placed_frames(frames: list, names: list[str], length: int, first: int, end: int) -> list:
    """A scene's frames (`Scene.frames`) for `_video.render_movie`: the last held up to `length` (narration running
    past the picture), `first` up to `end`, each view's canvas named by its index in `names`."""
    index = {name: i for i, name in enumerate(names)}
    held = frames + [frames[-1]] * (length - len(frames)) if frames else []
    return [[(index[v[0]], *v[1:]) for v in views] for views in held[first:end]]


def make_lanes(spec: scenes.Spec, scene: scenes.Scene, scale: float, horizon: int | None, jobs: int, frames: int,
               note=None) -> list[list]:
    """The lanes that draw `frames` frames of `scene` side by side, `jobs` at most (`_video.render_movie`,
    `_video.render_lanes`): each the scene's stages in `scene.stages`' order. A scene with a stage played in order (a
    replay on the emulator) is built again for each lane, the stages that don't shared; else one set serves them all."""
    names = list(scene.stages)
    first_lane = {name: scene.stage(name) for name in names}
    count = max(1, min(jobs, frames))
    lanes = [first_lane]
    if count > 1 and any(first_lane[n].in_order for n in names):
        if note is not None:
            note(f"making {count} lanes")
        shared = {n: scene.stages[n] for n in names if not first_lane[n].in_order}

        def lane(_i: int) -> dict:
            built = scenes.build(spec, scale, reuse=shared, horizon=horizon)
            return {n: built.stage(n) for n in names}

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, count - 1)) as pool:
            lanes += list(pool.map(lane, range(count - 1)))
    else:
        lanes = [first_lane] * count
    return [[lane[n]._inner for n in names] for lane in lanes]


class _Cancelled(Exception):
    pass


def render_frames(scene: scenes.Scene, lanes: list[list], first: int, end: int, progress=None,
                  cancelled=None) -> list[bytes]:
    """Frames `first` up to `end` of `scene` as RGB bytes, drawn by `lanes` (`make_lanes`) side by side
    (`_video.render_lanes`); `progress(done, total)` as they come; none when `cancelled()` turns true."""
    placed = placed_frames(scene.frames, list(scene.stages), len(scene.frames), first, end)

    def said(done: int, total: int):
        if cancelled is not None and cancelled():
            raise _Cancelled
        if progress is not None:
            progress(done, total)

    try:
        return _video.render_lanes(scene.width, scene.height, placed, lanes, progress=said)
    except _Cancelled:
        return []


def render(path: Path, out_dir: Path = MOVIES_DIR, *, scale: float = 1.0, start: int = 0,
           max_frames: int | None = None, span: tuple[str, str] | None = None, with_voice: bool = True,
           with_song: bool = True, with_game: bool = True, encoder: str = "auto", quality: int = 16,
           jobs: int | None = None, memory_gb: float = 16.0, note=None, progress=None) -> Movie:
    """The scene at `path` written to `out_dir` (`movie_path`): from frame `start`, `max_frames` of them (to its end
    without), or the frames `span` names (two moments, `scenes.span`: `("ox77", "3x5b#2")`), at `scale` of 1920 x
    1080; its narration, background song and replays' own sound each left out by its `with_` flag; H.264 by `encoder`
    (`auto`, `nvenc`, `x264`) at `quality`; `jobs` lanes drawing (a scene showing a replay is built again for each);
    at most `memory_gb` of frames in flight. `note(text)` says what is being made, `progress(written, total)` counts
    the frames written."""
    note = note or (lambda _text: None)
    spec = scenes.parse(path.read_text(encoding="utf-8"), path.stem, str(path))
    # A range's frames, and the horizon its replays are read to (a range ending at a place in the run: a little past
    # it), before anything is made.
    first, end, horizon = scenes.span(spec, *span) if span is not None else (start, None, None)
    made: dict = {}

    def make_sound():
        try:
            made["sound"] = prepare_sound(spec, with_voice, with_song, with_game, note, horizon)
        except BaseException as error:  # noqa: BLE001  (raised where the render waits for it)
            made["error"] = error

    sounding = threading.Thread(target=make_sound, daemon=True)
    sounding.start()
    note("making the scene")
    scene = scenes.build(spec, scale, horizon=horizon)
    sounding.join()
    if "error" in made:
        raise made["error"]
    sound = made["sound"]
    if sound.voice_note:
        raise MovieError(f"{sound.voice_note}; --no-voice renders it without narration")
    pcm, length, mixed = sound.mix(len(scene.frames))
    length = max(length, len(scene.frames))
    if first >= length:
        said = f"--range starts at frame {first}," if span is not None else f"--start {first} is"
        raise MovieError(f"{said} past the scene ({length} frames, the last {length - 1})")
    if end is None:
        end = length if max_frames is None else first + max_frames
    end = min(end, length)
    whole = span is None and first == 0 and end == length
    names = list(scene.stages)
    placed = placed_frames(scene.frames, names, length, first, end)

    inner = make_lanes(spec, scene, scale, horizon, jobs or min(16, os.cpu_count() or 4), end - first, note)

    out = movie_path(out_dir, spec.name, first, end, whole)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = None
    if pcm:
        wav = out_dir / f".{out.stem}.sound.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(voice.RATE)
            w.writeframes(pcm[first * FRAME_BYTES:end * FRAME_BYTES])
    note("")
    try:
        began = time.monotonic()
        codec = _video.render_movie(out, scene.width, scene.height, placed, inner, sound=wav, encoder=encoder,
                                    quality=quality, memory=int(memory_gb * 2 ** 30), progress=progress)
        seconds = time.monotonic() - began
    finally:
        if wav is not None:
            wav.unlink(missing_ok=True)
    return Movie(out, end - first, codec, seconds, sound.cue_report, sound.warnings + mixed)

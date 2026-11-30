"""trivideo.movie: where a movie goes, the frames and sound it is given, its lanes and its errors (no ROM, no
encoder: the scene's build, its sound and `_video.render_movie` are faked)."""

import concurrent.futures
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from trivideo import movie  # noqa: E402

SCENE = "cameras: {c: {canvas: overworld, fit: height}}\nshots: {s: {show: c, for: 10f}}\n"


def test_a_part_never_takes_the_whole_movies_file():
    out = Path("/m")
    assert movie.movie_path(out, "full-run", 0, 123884, True) == out / "full-run.mp4"
    assert movie.movie_path(out, "full-run", 600, 1200, False) == out / "full-run.600-1200.mp4"


def test_frames_name_their_stages_by_index_and_the_last_holds():
    view = lambda canvas, t: (canvas, 0.0, 0.0, 1.0, 4, 4, t, 0, 0, 0)  # noqa: E731
    frames = [[view("b", 0), view("a", 0)], [view("b", 1), view("a", 1)]]
    placed = movie.placed_frames(frames, ["a", "b"], 4, 1, 4)
    assert len(placed) == 3
    assert [v[0] for v in placed[0]] == [1, 0]
    assert placed[0][0][6] == 1, "frame 1 shows stage frame 1"
    assert placed[1] == placed[2] == placed[0], "past the picture the last frame holds"


class FakeStage:
    def __init__(self, in_order: bool):
        self.in_order, self._inner = in_order, object()


class FakeScene:
    width, height = 4, 4

    def __init__(self, in_order: bool):
        future = concurrent.futures.Future()
        future.set_result(FakeStage(in_order))
        self.stages = {"overworld": future}
        self.frames = [[("overworld", 0.0, 0.0, 1.0, 4, 4, t, 0, 0, 0)] for t in range(10)]

    def stage(self, name):
        return self.stages[name].result()


class FakeSound:
    """Frame f's 800 stereo samples are all f."""
    cue_report, warnings = ["cue @0:00"], []

    def __init__(self, voice_note: str = ""):
        self.voice_note = voice_note

    def mix(self, frames):
        return np.repeat(np.arange(frames, dtype="<i2"), 1600).tobytes(), frames, []


@pytest.fixture
def faked(tmp_path, monkeypatch):
    """The scene `t` and fakes of what `movie.render` calls; `calls` holds what `render_movie` was given."""
    path = tmp_path / "t.scene"
    path.write_text(SCENE)
    calls, builds = [], []
    state = {"in_order": False, "voice_note": "", "fail": False}

    def build(spec, scale, reuse=None, horizon=None):
        builds.append(reuse)
        return FakeScene(state["in_order"])

    def render_movie(out, width, height, placed, lanes, sound=None, **options):
        samples = None
        if sound is not None:
            with wave.open(str(sound), "rb") as w:
                samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        calls.append({"out": out, "placed": placed, "lanes": lanes, "sound": sound, "samples": samples, **options})
        if state["fail"]:
            raise ValueError("ffmpeg failed")
        Path(out).write_bytes(b"movie")
        return "libx264"

    monkeypatch.setattr(movie.scenes, "build", build)
    monkeypatch.setattr(movie, "prepare_sound", lambda spec, *flags: FakeSound(state["voice_note"]))
    monkeypatch.setattr(movie._video, "render_movie", render_movie)
    return path, calls, builds, state


def test_a_part_gets_its_frames_and_its_sound(faked, tmp_path):
    path, calls, _, _ = faked
    made = movie.render(path, tmp_path / "out", start=3, max_frames=4, jobs=1)
    assert made.path == tmp_path / "out" / "t.3-7.mp4" and made.frames == 4 and made.codec == "libx264"
    (call,) = calls
    assert [views[0][6] for views in call["placed"]] == [3, 4, 5, 6]
    frames_heard = call["samples"].reshape(-1, 1600)
    assert frames_heard.shape[0] == 4 and frames_heard[:, 0].tolist() == [3, 4, 5, 6]
    assert not call["sound"].exists(), "the sound file beside the movie is removed"


def test_a_scene_with_a_replay_gets_a_lane_each(faked, tmp_path):
    path, calls, builds, state = faked
    state["in_order"] = True
    movie.render(path, tmp_path, jobs=3)
    assert len(builds) == 3 and builds[0] is None, "built once, then once more for each other lane"
    assert all(reuse == {} for reuse in builds[1:]), "nothing to share: the one stage plays in order"
    assert len(calls[0]["lanes"]) == 3


def test_errors_say_what_and_leave_nothing(faked, tmp_path):
    path, _, _, state = faked
    with pytest.raises(movie.MovieError, match="--start 10 is past the scene"):
        movie.render(path, tmp_path, start=10)
    state["voice_note"] = "no voice: kokoro failed"
    with pytest.raises(movie.MovieError, match="--no-voice renders it without narration"):
        movie.render(path, tmp_path)
    state["voice_note"], state["fail"] = "", True
    with pytest.raises(ValueError, match="ffmpeg failed"):
        movie.render(path, tmp_path)
    assert not list(tmp_path.glob(".*.sound.wav")), "the sound file is removed when the render fails"

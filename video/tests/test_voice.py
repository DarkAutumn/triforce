"""trivideo.voice: each cue's snippet kept and dropped with the cue, recordings used as they are, the mix (a fake
voice instead of Kokoro; ffmpeg converts)."""

import math
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from trivideo import voice  # noqa: E402
from trivideo.scenes import Cue  # noqa: E402


def sine(path: Path, seconds: float, rate: int = 24_000, hz: float = 440.0):
    t = np.arange(int(seconds * rate)) / rate
    samples = (np.sin(2 * math.pi * hz * t) * 8000).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())


class FakeVoice:
    """Speaks every text as a sine of one second a word."""

    def __init__(self):
        self.spoken: list[str] = []

    def __call__(self, jobs, progress=None):
        for job in jobs:
            self.spoken.append(job["text"])
            sine(Path(job["out"]), len(job["text"].split()))


@pytest.fixture
def assets(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIVIDEO_ASSETS", str(tmp_path / "assets"))
    base = tmp_path / "video"
    base.mkdir()
    return base


def info(path: Path) -> tuple[int, int, int]:
    with wave.open(str(path), "rb") as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth()


def test_each_cue_is_spoken_once_and_kept(assets):
    fake = FakeVoice()
    cues = [Cue(0.0, "one two", 10), Cue(5.0, "three", 12)]
    paths, warnings = voice.speak("s", cues, fake, base=assets)
    assert not warnings and fake.spoken == ["one two", "three"]
    assert all(info(p) == (48_000, 1, 2) for p in paths)
    again, _ = voice.speak("s", cues, fake, base=assets)
    assert again == paths and fake.spoken == ["one two", "three"], "nothing spoken again"


def test_a_changed_cue_replaces_only_its_snippet(assets):
    fake = FakeVoice()
    first, _ = voice.speak("s", [Cue(0.0, "one two", 10), Cue(5.0, "three", 12)], fake, base=assets)
    kept = first[0].stat().st_mtime_ns
    second, _ = voice.speak("s", [Cue(0.0, "one two", 10), Cue(5.0, "three four", 12)], fake, base=assets)
    assert second[0] == first[0] and second[0].stat().st_mtime_ns == kept
    assert not first[1].exists() and second[1].exists()
    assert sorted(p.name for p in voice.voice_dir("s").iterdir()) == sorted(p.name for p in second)
    voice.speak("s", [Cue(0.0, "one two", 10)], fake, base=assets)
    assert [p.name for p in voice.voice_dir("s").iterdir()] == [first[0].name], "a removed cue leaves nothing"


def test_a_recording_is_used_and_replaces_the_spoken_snippet(assets):
    fake = FakeVoice()
    spoken, _ = voice.speak("s", [Cue(0.0, "hello there", 3)], fake, base=assets)
    (assets / "audio").mkdir()
    recording = assets / "audio" / "intro0.wav"
    sine(recording, 1.5, rate=44_100)
    before = recording.read_bytes()
    paths, warnings = voice.speak("s", [Cue(0.0, "hello there", 3, "audio/intro0.wav")], fake, base=assets)
    assert not warnings and fake.spoken == ["hello there"], "the recording is not spoken"
    assert info(paths[0]) == (48_000, 1, 2) and recording.read_bytes() == before
    assert not spoken[0].exists(), "the stand-in snippet went when the recording came"
    sine(recording, 2.5, rate=44_100)
    newer, _ = voice.speak("s", [Cue(0.0, "hello there", 3, "audio/intro0.wav")], fake, base=assets)
    assert newer[0] != paths[0] and not paths[0].exists() and voice.duration_of(newer[0]) == pytest.approx(2.5)


def test_a_missing_recording_is_spoken_instead(assets):
    fake = FakeVoice()
    paths, warnings = voice.speak("s", [Cue(0.0, "say it", 7, "audio/nope.wav")], fake, base=assets)
    assert fake.spoken == ["say it"] and paths[0].exists()
    assert warnings == ["cue @0:00 (line 7): audio/nope.wav is not there; spoken by the stand-in voice"]


def test_the_mix_places_each_cue_and_says_what_runs_over(assets):
    fake = FakeVoice()
    cues = [Cue(0.0, "one", 10), Cue(3.0, "two", 12)]   # a second spoken from 0:00, another from 0:03
    paths, _ = voice.speak("s", cues, fake, base=assets)
    pcm, frames, warnings = voice.mix(cues, paths, 600)
    assert frames == 600 and len(pcm) == 600 * 800 * 4 and not warnings
    track = np.frombuffer(pcm, dtype=np.int16)[::2]
    assert track[:48_000].any() and not track[48_200:144_000].any(), "silence between the cues"
    assert track[144_000:192_000].any(), "the second cue starts at 0:03"
    overlapping = [Cue(0.0, "one two", 10), Cue(1.0, "three", 12)]   # two seconds from 0:00 run into 0:01
    paths, _ = voice.speak("s", overlapping, fake, base=assets)
    _, _, warnings = voice.mix(overlapping, paths, 600)
    assert warnings == ["cue @0:00 (line 10) is still speaking when @0:01 starts (by 1.0 s)"]
    pcm, frames, warnings = voice.mix(overlapping, paths, 60)
    assert frames == 120 and len(pcm) == 120 * 800 * 4
    assert warnings[-1] == "the script runs 1.0 s past the picture; the last frame holds"


def test_music_plays_under_the_whole_scene(assets):
    fake = FakeVoice()
    cues = [Cue(0.0, "one", 10)]
    paths, _ = voice.speak("s", cues, fake, base=assets)
    asked = []

    def music(samples):
        asked.append(samples)
        return np.full(samples, 0.25, dtype=np.float32)

    pcm, frames, _ = voice.mix(cues, paths, 600, music)
    track = np.frombuffer(pcm, dtype=np.int16)[::2]
    assert asked == [600 * 800], "the music is asked for the whole scene"
    assert track[100_000] == round(0.25 * 32767), "music alone after the cue"
    assert track[1000] != track[100_000], "the cue over the music"
    pcm, frames, _ = voice.mix([], [], 120, music)
    assert frames == 120 and np.frombuffer(pcm, dtype=np.int16)[::2].min() == round(0.25 * 32767)

"""trivideo.music: a song captured once and kept, then played round its loop or once through (a fake capture
instead of the game's driver)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from trivideo import music  # noqa: E402
from trivideo.scenes import BackgroundSong  # noqa: E402


class FakeDriver:
    """A song of six samples, 0.0 .. 0.5, looping from its fourth."""

    def __init__(self):
        self.captured = 0

    def song_capture(self, song, rate):
        self.captured += 1
        return (np.arange(6, dtype=np.float32) / 10).tobytes(), 3


def test_a_song_is_captured_once_and_goes_round_its_loop(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIVIDEO_ASSETS", str(tmp_path))
    driver = FakeDriver()
    monkeypatch.setattr(music, "_video", driver)
    looping = music.render(BackgroundSong("overworld", 0.5, True), 12)
    assert np.allclose(looping, np.array([0, 1, 2, 3, 4, 5, 3, 4, 5, 3, 4, 5]) / 20, atol=1e-4)
    once = music.render(BackgroundSong("overworld", 1.0, False), 9)
    assert np.allclose(once, np.array([0, 1, 2, 3, 4, 5, 0, 0, 0]) / 10, atol=1e-4)
    assert driver.captured == 1, "the capture is kept and read back"
    assert music.capture_path("overworld").is_file()

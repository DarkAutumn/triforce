"""trivideo.progress: the speed of a count over its last seconds and the time left at it."""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from trivideo import progress  # noqa: E402


def test_the_rate_says_speed_and_time_left(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(progress, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    rate = progress.Rate()
    assert rate.said(0, 600) == ""
    now[0] = 102.0
    assert rate.said(120, 600) == ", 60.0 frames/s, 0:00:08 left"
    # Past the window, the speed counts from the last reading before it (102 s: 1480 frames in 48 s), not from the
    # start (32.0 a second).
    now[0] = 140.0
    rate.said(600, 6000)
    now[0] = 150.0
    assert rate.said(1600, 6000) == ", 30.8 frames/s, 0:02:23 left"

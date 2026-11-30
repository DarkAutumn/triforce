"""How fast a long piece of work is going: the speed over its last seconds and the time left at it (`video/view.py`'s
rendering note, `video/render.py`'s progress line)."""

from __future__ import annotations

import time


class Rate:
    """How fast a count is going, from its last `window` seconds: `said(done, total)` is
    ', 15.4 frames/s, 0:00:08 left' ('' until two readings apart in time and count)."""

    def __init__(self, window: float = 30.0):
        self.window = window
        # (time, count) of the readings within the window, and the one before it.
        self.seen: list[tuple[float, int]] = []

    def said(self, done: int, total: int) -> str:
        now = time.monotonic()
        self.seen.append((now, done))
        while len(self.seen) > 2 and now - self.seen[1][0] >= self.window:
            self.seen.pop(0)
        since, then = self.seen[0]
        if done <= then or now <= since:
            return ''
        fps = (done - then) / (now - since)
        left = round((total - done) / fps)
        return f', {fps:.1f} frames/s, {left // 3600}:{left // 60 % 60:02}:{left % 60:02} left'

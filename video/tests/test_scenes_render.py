"""trivideo.scenes.render: a batch waits for its stages without spinning (no ROM, frames faked)."""

import concurrent.futures
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from trivideo import _video, scenes  # noqa: E402


class FakeStage:
    _inner = None


def test_a_batch_waiting_on_one_stage_of_two_does_not_spin(monkeypatch):
    ready, late = concurrent.futures.Future(), concurrent.futures.Future()
    ready.set_result(FakeStage())
    threading.Timer(0.6, lambda: late.set_result(FakeStage())).start()
    monkeypatch.setattr(_video, "render_frames", lambda w, h, batch: [b"\0" * (w * h * 3) for _ in batch])
    # Two frames, each showing both stages.
    views = [("a", 0, 0, 1.0, 2, 2, 0, 0, 0, 0), ("b", 0, 0, 1.0, 2, 2, 0, 0, 0, 1)]
    scene = scenes.Scene(None, 2, 2, {"a": ready, "b": late}, [views, views], [(0, "s")])
    calls = []
    out = scenes.render(scene, progress=lambda done, total: calls.append(done))
    assert len(out) == 2
    # Waiting for `b` wakes twice a second at most (each wait times out at 0.5 s), not on `a` being made.
    assert len(calls) <= 4, calls

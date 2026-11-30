"""trivideo.sound: a scene's sound mixed for a length (no ROM, no Kokoro)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from trivideo.sound import Sound  # noqa: E402


def test_a_replays_sound_is_mixed_from_the_scenes_start():
    pcm, frames, warnings = Sound([], [], None, games=[np.full(1600, 0.25, dtype=np.float32)]).mix(3)
    assert (frames, warnings, len(pcm)) == (3, [], 3 * 800 * 4)
    stereo = np.frombuffer(pcm, dtype="<i2").reshape(-1, 2)
    assert stereo[0].tolist() == [8192, 8192]
    assert not stereo[1600:].any(), "silence after the replay's sound"


def test_nothing_to_hear_is_no_sound():
    assert Sound([], [], None).mix(3) == (None, 3, [])

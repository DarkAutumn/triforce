"""A scene's music (video/DESIGN.md "Scenes"): one of the game's songs, played by the game's own sound driver alone
(`zcore::tracks::SongPlayer`, through `trivideo._video.song`), under the whole scene. Made when the scene is built
(a few hundred milliseconds a minute); nothing is kept on disk."""

from __future__ import annotations

import numpy as np

from trivideo import _video

RATE = 48_000


def render(music, samples: int) -> np.ndarray:
    """`samples` samples (48 kHz, mono, float, full scale 1) of `music` (`scenes.Music`) at its volume: looping
    for as long as asked, or once through and then silence."""
    seconds = samples / RATE
    song = np.frombuffer(_video.song(music.song, seconds, RATE, not music.loop), dtype=np.float32)
    out = np.zeros(samples, dtype=np.float32)
    out[:min(samples, len(song))] = song[:samples] * music.volume
    return out

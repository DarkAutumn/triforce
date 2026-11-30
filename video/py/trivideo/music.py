"""A scene's background song (video/DESIGN.md "Scenes"): one of the game's songs, captured once by the game's own
sound driver alone (`zcore::tracks::capture`, through `trivideo._video.song_capture`) and kept under
assets_dir()/music/ as a WAV with its loop point; a scene plays it looping, or once through."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import wave
from pathlib import Path

import numpy as np

import trivideo
from trivideo import _video

RATE = 48_000
# Bump when what a capture holds changes (the driver, the synth, how the loop is found).
CAPTURE_VERSION = 1
_lock = threading.Lock()


def capture_path(song: str) -> Path:
    key = hashlib.sha1(json.dumps({"song": song, "rate": RATE, "version": CAPTURE_VERSION},
                                  sort_keys=True).encode()).hexdigest()[:20]
    return trivideo.assets_dir() / "music" / f"{song}-{key}.wav"


def capture(song: str) -> tuple[np.ndarray, int | None]:
    """The song captured whole (48 kHz mono float, full scale 1) and the sample its loop begins at (None for a song
    that ends): read from its file, or captured now and kept."""
    path = capture_path(song)
    with _lock:
        if not path.is_file():
            samples, loop = _video.song_capture(song, RATE)
            pcm = np.clip(np.rint(np.frombuffer(samples, dtype=np.float32) * 32767), -32768, 32767).astype(np.int16)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            with wave.open(str(tmp), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(pcm.tobytes())
            tmp.with_suffix(".json").write_text(json.dumps({"song": song, "loop_start": loop}))
            os.replace(tmp.with_suffix(".json"), path.with_suffix(".json"))
            os.replace(tmp, path)
        with wave.open(str(path), "rb") as w:
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32767
        loop = json.loads(path.with_suffix(".json").read_text())["loop_start"]
    return samples, loop


def render(background, samples: int) -> np.ndarray:
    """`samples` samples (48 kHz, mono, float, full scale 1) of `background` (`scenes.BackgroundSong`) at its volume:
    going round its loop for as long as asked, or once through and then silence."""
    song, loop = capture(background.song)
    out = np.zeros(samples, dtype=np.float32)
    if not background.loop or loop is None:
        n = min(samples, len(song))
        out[:n] = song[:n]
    else:
        body = song[loop:]
        head = min(samples, loop)
        out[:head] = song[:head]
        at = head
        while at < samples:
            n = min(len(body), samples - at)
            out[at:at + n] = body[:n]
            at += n
    return out * background.volume

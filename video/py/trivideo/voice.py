"""A scene's narration (video/DESIGN.md "Scenes"): each cue's recording, or the stand-in voice (Kokoro-82M) speaking
its text, kept per cue as a 48 kHz mono WAV under assets_dir()/voice/<scene>/ and deleted when the cue changes;
then mixed into one track for the scene."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

import trivideo

VOICE = "am_michael"  # the project's one stand-in voice
RATE = 48_000
SAMPLES_PER_FRAME = RATE // 60  # 800
VIDEO_DIR = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("kokoro_worker.py")
KOKORO = {"engine": "kokoro", "package": "0.9.4", "model": "hexgrad/Kokoro-82M", "voice": VOICE, "speed": 1.0}


class VoiceError(RuntimeError):
    """The voice could not be made: the message says what failed."""


def spoken_key(text: str) -> str:
    """The key of a cue spoken by the stand-in voice: its text and everything that makes the sound."""
    return hashlib.sha1(json.dumps({**KOKORO, "rate": RATE, "text": text}, sort_keys=True).encode()).hexdigest()[:20]


def file_key(path: Path) -> str:
    """The key of a cue's recording: the file, its size and its time."""
    st = path.stat()
    blob = {"file": str(path.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "rate": RATE}
    return hashlib.sha1(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:20]


def voice_dir(scene: str) -> Path:
    return trivideo.assets_dir() / "voice" / scene


def kokoro(jobs: list[dict], progress=None) -> None:
    """Speak each job ({"text", "voice", "out"}) with Kokoro in its own environment (`uv run --script`)."""
    with tempfile.TemporaryDirectory() as tmp:
        jobs_file = Path(tmp) / "jobs.json"
        jobs_file.write_text(json.dumps(jobs))
        try:
            run = subprocess.Popen(["uv", "run", "--script", str(WORKER), str(jobs_file)], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        except OSError as error:
            raise VoiceError(f"can't start uv for the voice: {error}") from None
        for line in run.stdout:
            try:
                done = json.loads(line)
            except ValueError:
                continue
            if progress is not None:
                progress(done["done"], done["of"])
        errors = run.stderr.read()
        if run.wait() != 0:
            tail = "\n".join(errors.strip().splitlines()[-20:])
            raise VoiceError(f"the voice (Kokoro) failed:\n{tail}")


def _convert(source: Path, out: Path):
    """`source` as 48 kHz mono 16-bit WAV at `out`, written whole or not at all."""
    tmp = out.with_suffix(".tmp.wav")
    run = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-ar", str(RATE), "-ac", "1", "-c:a",
                          "pcm_s16le", str(tmp)], capture_output=True, text=True)
    if run.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise VoiceError(f"ffmpeg could not read {source}: {run.stderr.strip()}")
    os.replace(tmp, out)


def speak(scene: str, cues, synthesize=kokoro, progress=None, base: Path = VIDEO_DIR) -> tuple[list[Path], list[str]]:
    """One 48 kHz mono WAV per cue (its recording converted, or its text spoken), and the warnings. Every other file
    of the scene's voice directory is deleted."""
    directory = voice_dir(scene)
    directory.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    paths: list[Path] = []
    to_speak: list[tuple[str, Path]] = []
    for cue in cues:
        source = base / cue.file if cue.file else None
        if source is not None and not source.is_file():
            warnings.append(f"cue {cue.stamp} (line {cue.line}): {cue.file} is not there; spoken by the stand-in voice")
            source = None
        if source is not None:
            out = directory / f"{file_key(source)}.wav"
            if not out.is_file():
                _convert(source, out)
        else:
            out = directory / f"{spoken_key(cue.text)}.wav"
            if not out.is_file() and all(o != out for _, o in to_speak):
                to_speak.append((cue.text, out))
        paths.append(out)
    if to_speak:
        with tempfile.TemporaryDirectory() as tmp:
            raws = [Path(tmp) / f"{i}.wav" for i in range(len(to_speak))]
            synthesize([{"text": text, "voice": VOICE, "out": str(raw)} for (text, _), raw in zip(to_speak, raws)],
                       progress)
            for (_, out), raw in zip(to_speak, raws):
                _convert(raw, out)
    keep = {p.name for p in paths}
    for stale in directory.iterdir():
        if stale.name not in keep:
            stale.unlink()
    return paths, warnings


def duration_of(path: Path) -> float:
    """A snippet's length in seconds."""
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def _samples(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise VoiceError(f"{path} is not 48 kHz mono 16-bit")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def mix(cues, paths, picture_frames: int, under=None) -> tuple[bytes, int, list[str]]:
    """The scene's sound as 48 kHz 16-bit stereo PCM: the narration, over `under` (the background song, the replays'
    own sound: a function of a number of samples giving that many float samples, full scale 1) when there is any; the
    scene's length in frames (the picture's, or longer when the narration runs on; `under` fills whatever it is) and
    the warnings."""
    snippets = [_samples(p) for p in paths]
    starts = [round(cue.seconds * RATE) for cue in cues]
    end = max((s + len(x) for s, x in zip(starts, snippets)), default=0)
    frames = max(picture_frames, math.ceil(end / SAMPLES_PER_FRAME))
    track = np.zeros(frames * SAMPLES_PER_FRAME, dtype=np.float32)
    warnings = []
    for i, (cue, start, snippet) in enumerate(zip(cues, starts, snippets)):
        track[start:start + len(snippet)] += snippet
        if i + 1 < len(cues) and start + len(snippet) > starts[i + 1]:
            over = (start + len(snippet) - starts[i + 1]) / RATE
            warnings.append(f"cue {cue.stamp} (line {cue.line}) is still speaking when {cues[i + 1].stamp} starts "
                            f"(by {over:.1f} s)")
    if under is not None:
        track += under(len(track)) * 32767
    if frames > picture_frames:
        warnings.append(f"the script runs {(frames - picture_frames) / 60:.1f} s past the picture; the last frame "
                        f"holds")
    mono = np.clip(np.rint(track), -32768, 32767).astype(np.int16)
    return np.repeat(mono, 2).tobytes(), frames, warnings

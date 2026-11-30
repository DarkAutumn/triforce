# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "kokoro==0.9.4",
#   "soundfile==0.14.0",
#   "pip",
#   "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
# ]
# ///
"""Speak text with Kokoro-82M (the video's stand-in narrator), in an environment of its own (`uv run --script`).

    uv run --script kokoro_worker.py JOBS.json

JOBS.json is a list of {"text": ..., "voice": ..., "out": ...}: each text is spoken with its voice and written to
`out` as 24 kHz float WAV. One line of JSON a job on stdout ({"done": n, "of": total})."""

import json
import sys

import numpy as np
import soundfile
import torch
from kokoro import KPipeline

RATE = 24_000
MODEL = "hexgrad/Kokoro-82M"


def pipeline_for(lang: str) -> KPipeline:
    if torch.cuda.is_available():
        try:
            return KPipeline(lang_code=lang, repo_id=MODEL, device="cuda")
        except Exception as error:  # noqa: BLE001  (any GPU trouble: the CPU speaks as well, slower)
            print(f"kokoro: cuda failed ({error}); using the cpu", file=sys.stderr)
    return KPipeline(lang_code=lang, repo_id=MODEL, device="cpu")


def main() -> int:
    with open(sys.argv[1], encoding="utf-8") as f:
        jobs = json.load(f)
    pipelines: dict[str, KPipeline] = {}
    for n, job in enumerate(jobs, 1):
        voice = job["voice"]
        pipeline = pipelines.get(voice[0]) or pipelines.setdefault(voice[0], pipeline_for(voice[0]))
        chunks = []
        for _, _, audio in pipeline(job["text"], voice=voice, speed=1.0):
            if audio is None:
                continue
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            chunks.append(np.asarray(audio, dtype=np.float32))
        if not chunks:
            print(f"kokoro: no audio for {job['text']!r}", file=sys.stderr)
            return 1
        soundfile.write(job["out"], np.concatenate(chunks), RATE, subtype="FLOAT")
        print(json.dumps({"done": n, "of": len(jobs)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

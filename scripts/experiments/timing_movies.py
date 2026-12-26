"""Every corpus movie on both of the console's timings, frame by frame (Dec 26, before the second became the default;
docs/architecture.md "The console's timing"): in how many frames the game's RAM differs, and whether a movie ends alike.

    for t in 1 2; do TRIFORCE_ZCORE_TIMING=$t tf ladder-golden -o target/timing/v$t; done      # jobs, a minute each
    python scripts/experiments/timing_movies.py target/timing/v1 target/timing/v2
"""
import sys
from pathlib import Path

import numpy as np

HEADER = 48             # TFGOLDEN: magic 8, version 2, domains 2, the movie's hash 32, records 4 (crates/movie)
RAM = 0                 # the first domain


def records(path: Path) -> np.ndarray:
    """``[records, domains]`` digests of a golden."""
    data = path.read_bytes()
    domains = int.from_bytes(data[10:12], 'little').bit_count()
    return np.frombuffer(data[HEADER:], '<u8').reshape(-1, domains)


def main(first: str, second: str) -> int:
    frames = differ = apart = 0
    movies = sorted(Path(first).glob('*.tfgolden'))
    for path in movies:
        a, b = records(path), records(Path(second) / path.name)
        ram = np.flatnonzero(a[:, RAM] != b[:, RAM])
        frames, differ, apart = frames + len(a), differ + len(ram), apart + (len(a) - 1 in ram)
        if len(ram):
            print(f"{path.stem}: RAM differs after {len(ram)} of {len(a)} frames, first {ram[0]}")
    print(f"{len(movies)} movies, {frames} frames: RAM differs after {differ}; {apart} movies end on another RAM")
    return int(apart > 0)


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))

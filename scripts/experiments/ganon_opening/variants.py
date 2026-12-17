"""The opening line's variants on saved 9x42 arrival states (measure.py --states-dir).

variants.py OUT.jsonl STATES_DIR --variant NAME:ROW:COL[:WAIT[:SCENE]] ... [--jobs 8]
Each variant: SCENE (NONE, or UP) held through the scene, Up to row ROW, Left until X <= COL, A (measure.play_line).
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure import play_line  # noqa: E402


def one(job):
    path, variants = job
    state = Path(path).read_bytes()
    row = dict(state=Path(path).name)
    for name, r, c, w, scene in variants:
        row[name] = play_line(state, wait=w, row=r, col=c, scene=scene)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("states")
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    variants = []
    for v in args.variant:
        name, r, c, *rest = v.split(":")
        variants.append((name, int(r, 16), int(c, 16), int(rest[0]) if rest else 0, rest[1] if len(rest) > 1 else "NONE"))
    jobs = [(str(p), variants) for p in sorted(Path(args.states).glob("*.state"))]
    with open(args.out, "w") as f, mp.Pool(args.jobs) as pool:
        for row in pool.imap_unordered(one, jobs):
            f.write(json.dumps(row) + "\n")

if __name__ == "__main__":
    main()

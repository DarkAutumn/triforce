"""Where a network's 9x42 time goes: from control, the frame of every sword hit, of the silver arrow's kill, and of
leaving the room, with the hurts. decompose.py OUT.jsonl REPLAY_DIR=CHAIN.jsonl [--limit N] [--jobs 8]"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure import Tracker, View, reached  # noqa: E402
from triforce import _native as n  # noqa: E402

LIMIT = 6000


def one(path):
    data = Path(path).read_bytes()
    rooms = [e for e in n.Replay(data).events() if e["type"] == "room"]
    p = n.ReplayPlayer(data)
    rows = []
    for index, e in enumerate(rooms):
        if index == 0 or (e["level"], e["room"]) != (9, 0x42):
            continue
        p.seek(e["frame"])
        v = View(p.ram())
        while not v.control() and p.step(1):
            v = View(p.ram())
        if not v.control():
            continue
        t = Tracker(v)
        hits, hp, brown, kill, prev = [], v.r("ObjHP", 1), None, None, v
        while t.k < LIMIT and not t.died and not t.left:
            if p.step(1) == 0:
                break
            v = View(p.ram())
            t.see(v)
            if v.r("ObjHP", 1) < hp:
                hits.append((t.k, v.ganon(), v.r("FrameCounter") & 63))
            if brown is None and v.r("ObjState", 1) and not prev.r("ObjState", 1):
                brown = t.k
            if kill is None and v.r("Ganon_ObjDyingCount", 1):
                kill = t.k
            hp, prev = v.r("ObjHP", 1), v
        rows.append(dict(replay=path, index=index, sword=t.start["sword"], hits=hits, brown=brown, kill=kill,
                         left=t.k if t.left else None, died=t.died, hurts=t.hurts))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    paths = []
    for spec in args.specs:
        d, chain = spec.split("=")
        paths += [str(next(Path(d).glob(f"{s:08d}-*.tfreplay"))) for s in sorted(reached(chain))[: args.limit]]
    with open(args.out, "w") as f, mp.Pool(args.jobs) as pool:
        for rows in pool.imap_unordered(one, paths):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()

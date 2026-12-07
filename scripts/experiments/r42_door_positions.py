"""Stage85: per overworld door, the walk's state beside the harvested arrivals: where Link stands (x, y at the state's
first playable frame, `Game.load` as r40_states.py reads a state), the walk's against the arrivals' median and
spread, and the share of arrivals 8 px or more off the walk's on the axis along the door's edge.
    python door_positions.py HARVEST_DIR [FAMILY ...]     (default every ow-* family folder)"""
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from triforce._native import Game
from triforce.paths import STATES_DIR

MODE, LX, LY = 0x12, 0x70, 0x84
PLAYABLE = (5,)


def where(g, path):
    g.load(str(path), randomize_rng=False, controllable=True)
    for _ in range(600):
        if g.read(MODE) in PLAYABLE:
            break
        g.press('NONE', 1)
    return g.read(LX), g.read(LY)


def main():
    root = Path(sys.argv[1])
    families = sys.argv[2:] or sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith('ow-'))
    g = Game(seed=0, states_dir=str(STATES_DIR), route='d3first')
    print('| family | door | arrivals | walk (x, y) | arrivals x median [p10-p90] | y median [p10-p90] | off 8+ px |')
    print('|---|---|---:|---|---|---|---:|')
    for family in families:
        doors = defaultdict(list)
        for f in sorted((root / family).glob('*.state')):
            door = f.name.split('_h')[0]                       # d3first_0_4ce_h1001_1.state -> d3first_0_4ce
            doors[door].append(f)
        for door, files in sorted(doors.items()):
            walk = Path(STATES_DIR) / f'{door}_0.state'
            if not walk.exists():
                continue
            wx, wy = where(g, walk)
            xs, ys = zip(*(where(g, f) for f in files))
            edge = door.split('_')[2][-1]                      # the entry side: e/w doors vary in y, n/s in x
            along = ys if edge in 'ew' else xs
            ref = wy if edge in 'ew' else wx
            off = sum(abs(v - ref) >= 8 for v in along) / len(along)

            def spread(v):
                s = sorted(v)
                return f"{median(s):.0f} [{s[len(s) // 10]}-{s[(9 * len(s)) // 10]}]"
            print(f"| {family} | {door} | {len(files)} | ({wx}, {wy}) | {spread(xs)} | {spread(ys)} | "
                  f"{'**' if off >= 0.2 else ''}{100 * off:.0f}%{'**' if off >= 0.2 else ''} |", flush=True)


if __name__ == '__main__':
    main()

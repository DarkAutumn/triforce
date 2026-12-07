"""2.0.3.0 (Stage85, Dec 7; M28): per overworld door, the walk's state beside the harvested arrivals: where Link stands
(x, y at the state's first playable frame, `Game.load` as r40_states.py reads a state), the walk's against the
arrivals' median and spread, and the share of arrivals 8 px or more off the walk's along the door's edge (y for an E
or W door, x for N or S; both for a cave, a return or a stairs door, whose side is no edge).
    python scripts/experiments/r42_door_positions.py HARVEST_DIR [FAMILY ...]   (default every ow-* family folder)"""
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from triforce._native import Game
from triforce.paths import STATES_DIR

MODE, LX, LY = 0x12, 0x70, 0x84
PLAYABLE = (5, 9, 11)                   # r40_states.py's: play, and the two modes a state may be saved in mid-scroll


def where(g, path):
    g.load(str(path), randomize_rng=False, controllable=True)
    for _ in range(600):
        if g.read(MODE) in PLAYABLE:
            break
        g.press('NONE', 1)
    assert g.read(MODE) in PLAYABLE, f"{path}: mode {g.read(MODE)}"
    return g.read(LX), g.read(LY)


def spread(values):
    s = sorted(values)
    return f"{median(s):.0f} [{s[len(s) // 10]}-{s[(9 * len(s)) // 10]}]"


def main():
    root = Path(sys.argv[1])
    families = sys.argv[2:] or sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith('ow-'))
    g = Game(seed=0, states_dir=str(STATES_DIR), route='d3first')
    print('| family | door | arrivals | walk (x, y) | arrivals x median [p10-p90] | y median [p10-p90] | off 8+ px |')
    print('|---|---|---:|---|---|---|---:|')
    for family in families:
        doors = defaultdict(list)
        for f in sorted((root / family).glob('*.state')):
            doors[f.name.split('_h')[0]].append(f)              # d3first_0_4ce_h1001_89.state -> d3first_0_4ce
        for door, files in sorted(doors.items()):
            xs, ys = zip(*(where(g, f) for f in files))
            walk = Path(STATES_DIR) / f'{door}_0.state'
            if not walk.exists():
                print(f"| {family} | {door} | {len(files)} | no walk state | {spread(xs)} | {spread(ys)} | - |")
                continue
            wx, wy = where(g, walk)
            side = door.split('_')[2][2:]                       # '4ce' -> 'e'; '21cave' -> 'cave'; '37r' -> 'r'
            axes = [(ys, wy)] if side in ('e', 'w') else [(xs, wx)] if side in ('n', 's') else [(xs, wx), (ys, wy)]
            off = sum(any(abs(v[i] - ref) >= 8 for v, ref in axes) for i in range(len(files))) / len(files)
            mark = '**' if off >= 0.2 else ''
            print(f"| {family} | {door} | {len(files)} | ({wx}, {wy}) | {spread(xs)} | {spread(ys)} | "
                  f"{mark}{100 * off:.0f}%{mark} |", flush=True)


if __name__ == '__main__':
    main()

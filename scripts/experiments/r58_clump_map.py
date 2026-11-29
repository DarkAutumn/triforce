"""Clump58 (docs/experiments/round40.md §7e): where Darknuts bunch in a room, read from the game.

For each Link position of a room (corner on an 8-pixel grid, his 16x16 box on open floor), Link is held there with
his invincibility timer kept up (no touch moves or hurts him; he presses nothing) while the room plays on from its
route entry state; every frame of `--frames` after `--warm` the live Darknuts' corners are read. The monsters'
chase target flips between Link and his mirror (255 - X, 255 - Y) (asm:Mode5Play_UpdateWorld@CheckChaseTarget) and
each Darknut turns toward it at its grid points (asm:Wanderer_MoveAndTurn), so where they gather around a standing
Link is the game's answer to "where is the clump spot in this room", walls, blocks and statues included.

    python scripts/experiments/r58_clump_map.py OUT.json [--rooms 3_59n,5_05e,...] [--seeds 4] [--frames 1200]
        [--warm 240] [--step 8] [--workers 16]
    python scripts/experiments/r58_clump_map.py show OUT.json

Per position: `near` the mean count of live Darknuts within 32 pixels (corners, Euclidean) a frame, `near24` and
`near48` the same at 24 and 48, `dist` their mean distance, `live` the mean count alive (none die: Link never
attacks). A job of the machine's queue (`triforce job run`).
"""

import argparse
import json
import math
import multiprocessing
import sys

from triforce import _native

ROOMS = {
    '3_59n': 'd3first_3_59n_0',
    '5_05e': 'd3first_5_05e_0',
    '5_64e': 'd3first_5_64e_0',
    '8_5es': 'd3first_8_5es_0',
    '8_3es': 'd3first_8_3es_0',
}
DARKNUTS = (0x0B, 0x0C)
LINK_X, LINK_Y, LINK_INVINCIBLE = 0x70, 0x84, 0x4F0
TOP = 61  # the room's tile row 0 is Y 61 on Link's corner grid (render_grid)
OPEN = set('.eL')
HOTSPOT = (127.5, 127.5)  # Link's corner where he and his mirror meet


def floor(state_name):
    g = _native.Game(seed=0, route='d3first')
    grid = g.load(state_name).render_grid().splitlines()[1:]
    return [row[4:] for row in grid]


def link_positions(grid, step):
    """Link corners whose 16x16 box covers only open floor (no wall, block, statue or door tile)."""
    out = []
    for y in range(TOP + 16, TOP + 8 * 18, step):
        for x in range(16, 240, step):
            tiles = [(tx, ty) for tx in range(x // 8, (x + 15) // 8 + 1) for ty in range((y - TOP) // 8, (y - TOP + 15) // 8 + 1)]
            if all(0 <= ty < len(grid) and tx < len(grid[ty]) and grid[ty][tx] in OPEN for tx, ty in tiles):
                out.append((x, y))
    return out


def hold(args):
    state_name, x, y, seeds, frames, warm = args
    sums = {'near': 0.0, 'near24': 0.0, 'near48': 0.0, 'dist': 0.0, 'live': 0.0, 'n': 0, 'pairs': 0}
    for seed in range(seeds):
        g = _native.Game(seed=seed, route='d3first')
        g.load(state_name, seed=seed)
        for f in range(warm + frames):
            g.write(LINK_X, x)
            g.write(LINK_Y, y)
            g.write(LINK_INVINCIBLE, 0x30)
            s = g.press(0, 1)
            if f < warm:
                continue
            nuts = [e for e in s.enemies if e['id'] in DARKNUTS and e['active'] and not e['dying']]
            sums['n'] += 1
            sums['live'] += len(nuts)
            for e in nuts:
                d = math.hypot(e['x'] - x, e['y'] - y)
                sums['dist'] += d
                sums['pairs'] += 1
                sums['near'] += d < 32
                sums['near24'] += d < 24
                sums['near48'] += d < 48
    n = max(sums['n'], 1)
    return {'x': x, 'y': y, 'near': sums['near'] / n, 'near24': sums['near24'] / n, 'near48': sums['near48'] / n,
            'live': sums['live'] / n, 'dist': sums['dist'] / max(sums['pairs'], 1),
            'hotspot': math.hypot(x - HOTSPOT[0], y - HOTSPOT[1])}


def measure(ns):
    out = {'frames': ns.frames, 'warm': ns.warm, 'seeds': ns.seeds, 'step': ns.step, 'rooms': {}}
    with multiprocessing.Pool(ns.workers) as pool:
        for room in ns.rooms.split(','):
            state = ROOMS[room]
            grid = floor(state)
            jobs = [(state, x, y, ns.seeds, ns.frames, ns.warm) for x, y in link_positions(grid, ns.step)]
            cells = pool.map(hold, jobs)
            out['rooms'][room] = {'state': state, 'grid': grid, 'cells': cells}
            best = max(cells, key=lambda c: c['near'])
            print(f"{room}: {len(cells)} positions; most Darknuts within 32 px at ({best['x']}, {best['y']}): "
                  f"{best['near']:.2f}", flush=True)
    with open(ns.out, 'w') as f:
        json.dump(out, f)
    show(out)


def show(data):
    for room, r in data['rooms'].items():
        cells = {(c['x'], c['y']): c for c in r['cells']}
        top = max(c['near'] for c in r['cells'])
        xs = sorted({x for x, _ in cells})
        ys = sorted({y for _, y in cells})
        print(f"\n{room} ({r['state']}): Darknuts within 32 px of a held Link, per frame (x10; max {top:.2f}; "
              f"'*' >= 80% of max, '+' >= 60%)")
        print('  y\\x ' + ''.join(f'{x:>4}' for x in xs))
        for y in ys:
            row = []
            for x in xs:
                c = cells.get((x, y))
                if c is None:
                    row.append('   #')
                else:
                    mark = '*' if c['near'] >= 0.8 * top else '+' if c['near'] >= 0.6 * top else ' '
                    row.append(f"{min(99, round(10 * c['near'])):>3}{mark}")
            print(f'{y:>5} ' + ''.join(row))
        # By distance from the hotspot (the game's fixed point), the room's own profile.
        bands = [(0, 16), (16, 32), (32, 48), (48, 64), (64, 96), (96, 999)]
        print('  from (127.5, 127.5): ' + ', '.join(
            f"{lo}-{hi if hi < 999 else '+'}: {sum(c['near'] for c in b) / len(b):.2f} ({len(b)})"
            for lo, hi in bands if (b := [c for c in r['cells'] if lo <= c['hotspot'] < hi])))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == 'show':
        with open(sys.argv[2]) as f:
            show(json.load(f))
        return
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--rooms', default=','.join(ROOMS))
    p.add_argument('--seeds', type=int, default=4)
    p.add_argument('--frames', type=int, default=1200)
    p.add_argument('--warm', type=int, default=240)
    p.add_argument('--step', type=int, default=8)
    p.add_argument('--workers', type=int, default=16)
    measure(p.parse_args())


if __name__ == '__main__':
    main()

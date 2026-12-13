"""2.0.4.0 (T4): the stuck-curriculum rule (`curriculum.stuck: {episodes, success}`, `env::curriculum`) replayed on
the teachers' training logs, to choose its numbers (docs/lab.md "Two curriculum switches").

Every ``<runs>/gen[23]-*/*/metrics.jsonl``: per family and start room (``family/<key>/room/<room>/<entry>/
curriculum_episodes``, ``curriculum_success_rate``, ``curriculum_point``, 2.0.2.x on), the starts and wins since the
room's mean point last moved, iteration by iteration, judged in blocks of ``episodes`` starts as the native rule does:
a block won at a share under ``success`` flags the room, any other block starts the next. Printed per grid cell: rooms
flagged, those whose point never moved again in the run, those whose point moved later (by itself, after how long);
and the flagged rooms of the cells named by ``--detail``. An approximation of the native rule: it counts a room's
tracks together (a variant beside its door's track) and every curriculum start in the room, the native rule only the
starts of the track's current stage, and an iteration's starts as one step (a block may close a few starts late).

    .venv/bin/python scripts/experiments/r44_t4_stuck_measure.py [--runs ~/triforce-shared/runs]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

KEY = re.compile(r'^family/([^/]+)/room/([^/]+/[^/]+)/curriculum_(episodes|success_rate|point)$')
GRID = [(n, s) for n in (200, 300, 400, 800, 1600) for s in (0.02, 0.05, 0.1)]


def series(path: Path) -> dict:
    """(family, room/entry) -> [(iteration, curriculum starts, wins, mean point)]."""
    rows = defaultdict(list)
    with open(path, encoding='utf-8') as f:
        for n, line in enumerate(f):
            d = json.loads(line)
            got = defaultdict(dict)
            for k, v in d.items():
                m = KEY.match(k)
                if m:
                    got[(m[1], m[2])][m[3]] = v
            for key, g in got.items():
                if 'point' in g:
                    episodes = g.get('episodes') or 0
                    rows[key].append((d.get('iteration', n), episodes, g.get('success_rate', 0.0) * episodes,
                                      g['point']))
    return rows


def simulate(rows: list, episodes: int, success: float):
    """(flag iteration, point, starts in the flagged block, the iteration the point moved after it or None, the point
    then), or None."""
    since_e = since_s = 0.0
    last, flagged = None, None
    for it, e, won, point in rows:
        if last is not None and abs(point - last) > 1e-9:
            if flagged is not None:
                return (*flagged, it, point)
            since_e = since_s = 0.0
        last = point
        since_e += e
        since_s += won
        if flagged is None and since_e >= episodes:
            if since_s < success * since_e:
                flagged = (it, point, since_e)
            since_e = since_s = 0.0
    return (*flagged, None, None) if flagged else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', default=str(Path.home() / 'triforce-shared/runs'))
    parser.add_argument('--detail', nargs='*', default=['300:0.05'], metavar='EPISODES:SUCCESS')
    args = parser.parse_args()
    detail = {(int(a), float(b)) for a, b in (d.split(':') for d in args.detail)}
    runs = sorted(Path(args.runs).glob('gen[23]-*/*/metrics.jsonl'))
    totals = defaultdict(lambda: [0, 0, 0])
    shown, rooms = [], 0
    for path in runs:
        run = f'{path.parent.parent.name}/{path.parent.name}'
        for key, rows in series(path).items():
            if not any(e for _, e, _, _ in rows):
                continue
            rooms += 1
            for cell in sorted(set(GRID) | detail):
                got = simulate(rows, *cell)
                if got:
                    totals[cell][0] += 1
                    totals[cell][1 if got[3] is None else 2] += 1
                    if cell in detail:
                        shown.append((cell, run, *key, got))
    print(f'{len(runs)} runs, {rooms} room curricula')
    for (n, s), (flagged, stayed, moved) in sorted(totals.items()):
        print(f'  episodes {n:5d} success {s:.2f}: {flagged:3d} flagged, {stayed:3d} never moved again, '
              f'{moved:3d} moved later')
    for (n, s), run, family, room, (it, point, eps, moved, to) in shown:
        later = f'moved at it{moved} to {to:.3f}' if moved is not None else 'never moved again'
        print(f'  [{n}, {s}] {run} {family} {room}: flagged it{it} at point {point:.3f} after {eps:.0f} starts; {later}')


if __name__ == '__main__':
    main()

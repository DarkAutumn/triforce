#!/usr/bin/env python3
"""One room's visits in two or more sets of chain runs (docs/training-preflight.md P8, P11; Stage60's
``target/s60/arrivals.py`` made durable): per set, the arrivals (hearts, containers, bombs own and on the route's
ledger, bombs cheated), how visits ended, hearts lost a visit, frames, and visits passed by whole hearts on arrival;
then, for the first two sets, the runs paired by scope and seed.

Read-only, a few seconds; run it with any checkout's Python:

    python scripts/room_arrivals.py 4 0x13 --chains 2.0.1.0=preset:2.0.1.0 --chains 2.0.2.0=preset:2.0.2.0 \\
      [--chains new=PATH/*.jsonl] [--scope d4]

A set is ``LABEL=preset:VERSION`` (the version's teachers' step-1 chains in the store), ``LABEL=whole:VERSION`` (the
landed version's whole games from power on: the hearts and bag real play brings, M24) or ``LABEL=FILE[,FILE...]``
(globs); a part that matches no file stops it. Runs pair by the file's scope (its name past the set's common prefix)
and seed. A visit is the run's first visit to the room (not in a cave)."""

import argparse
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from preflight_presets import chain_files


def visits(files: list, level: int, room: str, scope) -> dict:
    """(scope, seed) -> the run's first visit to the room, with whether it was the run's last room."""
    prefix = os.path.commonprefix([Path(f).name for f in files]) if len(files) > 1 else ''
    out = {}
    for path in files:
        name = Path(path).name[len(prefix):].removesuffix('.jsonl')
        if scope and not Path(path).name.endswith(f'-{scope}.jsonl'):
            continue
        with open(path) as file:
            for line in file:
                if not line.strip():
                    continue
                r = json.loads(line)
                for i, v in enumerate(r['rooms']):
                    if v['level'] == level and v['room'].lower() == room and not v['in_cave']:
                        out[(name, r['seed'])] = dict(v, last=i == len(r['rooms']) - 1, reason=r.get('reason', ''))
                        break
    return out


def summary(label: str, vs: dict) -> list:
    if not vs:
        return [f"{label}: no visit"]
    m = lambda f: statistics.mean(f(v) for v in vs.values())
    ends = Counter(('died' if v['health_out'] <= 0 else v['outcome']) if v['last'] else 'passed' for v in vs.values())
    died = [v['frames'] for v in vs.values() if v['last'] and v['health_out'] <= 0]
    by = defaultdict(lambda: [0, 0])
    for v in vs.values():
        b = by[min(int(v['health_in']), 8)]
        b[0] += 1
        b[1] += not v['last']
    return [f"{label}: {len(vs)} arrivals; hearts in {m(lambda v: v['health_in']):.2f} of "
            f"{m(lambda v: v['max_health']):.1f}, bombs in {m(lambda v: v['bombs_in']):.2f} (route "
            f"{m(lambda v: v.get('route_bombs_in', 0)):.2f}), cheated bombs {m(lambda v: v.get('cheated_bombs', 0)):.2f}; "
            f"hearts lost {m(lambda v: max(0, v['health_in'] - v['health_out'])):.2f} a visit; frames median "
            f"{statistics.median(v['frames'] for v in vs.values()):.0f}; ends {dict(ends)}; time to death median "
            f"{statistics.median(died) if died else 0:.0f} frames",
            '   passed by whole hearts on arrival: ' + ', '.join(f'{k}: {p}/{n}' for k, (n, p) in sorted(by.items()))]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('level', type=int)
    parser.add_argument('room', help="0x13")
    parser.add_argument('--chains', action='append', required=True, metavar='LABEL=preset:VERSION|FILE,...')
    parser.add_argument('--scope', default=None, help="only the files of this scope (d4, post-d3, ...)")
    args = parser.parse_args(argv)
    sets = []
    for spec in args.chains:
        label, _, files = spec.partition('=')
        sets.append((label, visits(chain_files(files), args.level, args.room.lower(), args.scope)))
    for label, vs in sets:
        print('\n'.join(summary(label, vs)))
    if len(sets) >= 2:
        (la, a), (lb, b) = sets[:2]
        both = set(a) & set(b)
        print(f"paired: {len(both)} (scope, seed) reached it in both; passed {la} {sum(not a[s]['last'] for s in both)}, "
              f"{lb} {sum(not b[s]['last'] for s in both)}")
        same = [s for s in both if a[s]['health_in'] == b[s]['health_in']]
        print(f"  same hearts on arrival: {len(same)}; passed {la} {sum(not a[s]['last'] for s in same)}, "
              f"{lb} {sum(not b[s]['last'] for s in same)}")
    return 0


if __name__ == '__main__':
    sys.exit(main())

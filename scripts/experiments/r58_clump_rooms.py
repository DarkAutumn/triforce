"""Clump58 (docs/experiments/round40.md §7e): the five Darknut fight rooms in chain files, arm against arm.

    python scripts/experiments/r58_clump_rooms.py BASE.jsonl[,MORE.jsonl] ARM.jsonl[,MORE.jsonl] [...] [--labels a,b,..]
    python scripts/experiments/r58_clump_rooms.py --segments BASE.jsonl ARM.jsonl [...] [--labels a,b,..]

Each argument is one arm: its chain files (comma-joined; e.g. a segment's leg and entrance) pooled. Per room visit of
the five rooms (3x59 from N, 5x05 from E, 5x64 from E, 8x5e, 8x3e; by room and entry step), each arm's: visits, the
share left by the right exit, deaths, hearts lost a visit (health in + hearts healed - health out), frames a visit
(all, and of the visits out), and from the chain's `clump_<field>` (records made on Clump58's code): Darknut kills and
those from the spot a visit, and the share of the fight's frames spent in it. The first arm is the base: every other
arm's difference from it is given ± one standard error (unpaired: the visits are the runs that reached the room).
`--segments`: one scope's file an arm, paired by seed with the first (success, frames of a win, hearts left).
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOMS = {(3, '0x59'): '3x59', (5, '0x05'): '5x05', (5, '0x64'): '5x64', (8, '0x5e'): '8x5e', (8, '0x3e'): '8x3e'}


def visits(paths):
    """{room: [visit, ...]}: the first visit of each run to each of the five rooms where Darknuts were alive on
    entering (3x59's later passes cross it cleared)."""
    out = defaultdict(list)
    for path in paths:
        for line in Path(path).read_text().splitlines():
            run = json.loads(line)
            seen = set()
            for v in run['rooms']:
                name = ROOMS.get((v['level'], v['room']))
                if name is None or v.get('in_cave') or name in seen or not v.get('goal_alive_in'):
                    continue
                seen.add(name)
                out[name].append(v)
    return out


def lost(v):
    return max(0.0, v['health_in'] + v.get('hearts_healed', 0.0) - v['health_out'])


def mean_se(xs):
    if not xs:
        return math.nan, math.nan
    m = statistics.fmean(xs)
    return m, (statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else math.nan)


def measures(vs):
    out = [v for v in vs if v['outcome'] == 'exit-correct']
    clump = [v for v in vs if v.get('clump_kills') is not None]
    fight = sum(v['clump_fight_frames'] for v in clump)
    return {
        'visits': len(vs),
        'out': ([float(v['outcome'] == 'exit-correct') for v in vs]),
        'deaths': sum(v['outcome'] == 'death' for v in vs),
        'lost': [lost(v) for v in vs],
        'frames': [float(v['frames']) for v in vs],
        'frames_out': [float(v['frames']) for v in out],
        'kills': [float(v['clump_kills']) for v in clump],
        'spot_kills': [float(v['clump_spot_kills']) for v in clump],
        'spot_share': (sum(v['clump_spot_frames'] for v in clump) / fight) if fight else math.nan,
    }


def fmt(m, se, scale=1.0, digits=2):
    return f"{m * scale:.{digits}f}" if math.isnan(se) else f"{m * scale:.{digits}f} ± {se * scale:.{digits}f}"


def diff(a, b):
    (ma, sa), (mb, sb) = mean_se(a), mean_se(b)
    return ma - mb, math.hypot(sa, sb)


def segments(paths, labels):
    """One scope's chain file per arm, paired by seed with the first: success and its paired difference ± one SE,
    median frames of a won run, the paired mean difference of frames on the seeds both won, health at the end of a
    won run, and where the failed runs end."""
    runs = [{r['seed']: r for r in map(json.loads, Path(p).read_text().splitlines())} for p in paths]
    base = runs[0]
    ok = lambda r: r['result'] == 'success'
    end = lambda r: f"{r['rooms'][-1]['level']}x{int(r['rooms'][-1]['room'], 16):02x}"
    print('| arm | runs | success | − base | median frames of a win | frames, both won − base | hearts left a win | '
          'ends |')
    print('|---|---:|---:|---:|---:|---:|---:|---|')
    for label, arm in zip(labels, runs):
        seeds = sorted(set(arm) & set(base))
        rate = statistics.fmean(ok(arm[s]) for s in seeds)
        won = [arm[s] for s in seeds if ok(arm[s])]
        hearts = statistics.fmean(r['rooms'][-1]['health_in'] for r in won if r['rooms']) if won else math.nan
        ends = defaultdict(int)
        for s in seeds:
            if not ok(arm[s]) and arm[s]['rooms']:
                ends[end(arm[s])] += 1
        cells = [label, str(len(seeds)), f'{rate:.1%}', '', '', '', f'{hearts:.2f}',
                 ', '.join(f'{k} {v}' for k, v in sorted(ends.items(), key=lambda kv: -kv[1])[:4])]
        cells[4] = f"{statistics.median(r['frames'] for r in won):,.0f}" if won else '-'
        if arm is not base:
            d = [ok(arm[s]) - ok(base[s]) for s in seeds]
            cells[3] = fmt(100 * statistics.fmean(d), 100 * statistics.stdev(d) / math.sqrt(len(d)), digits=1)
            both = [arm[s]['frames'] - base[s]['frames'] for s in seeds if ok(arm[s]) and ok(base[s])]
            cells[5] = fmt(*mean_se([float(x) for x in both]), digits=0) + f' ({len(both)})'
        print('| ' + ' | '.join(cells) + ' |')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('arms', nargs='+')
    p.add_argument('--labels')
    p.add_argument('--segments', action='store_true', help='one scope a file: the paired segment table')
    ns = p.parse_args()
    labels = ns.labels.split(',') if ns.labels else [Path(a.split(',')[0]).stem for a in ns.arms]
    if ns.segments:
        segments(ns.arms, labels)
        return
    data = [visits(a.split(',')) for a in ns.arms]
    base = data[0]
    print('| room | arm | visits | out | deaths | hearts lost a visit | frames a visit | frames, out | '
          'Darknut kills a visit | from the spot | spot share of the fight |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for room in ROOMS.values():
        b = measures(base.get(room, []))
        for label, arm in zip(labels, data):
            m = measures(arm.get(room, []))
            row = [room, label, str(m['visits'])]
            for key, scale, digits in (('out', 100, 1), ('deaths', 1, 0), ('lost', 1, 2), ('frames', 1, 0),
                                       ('frames_out', 1, 0), ('kills', 1, 2), ('spot_kills', 1, 2)):
                if key == 'deaths':
                    row.append(str(m['deaths']))
                    continue
                cell = fmt(*mean_se(m[key]), scale, digits)
                if arm is not base and m[key] and b[key]:
                    cell += f" ({fmt(*diff(m[key], b[key]), scale, digits)})"
                row.append(cell)
            row.append('-' if math.isnan(m['spot_share']) else f"{m['spot_share']:.1%}")
            print('| ' + ' | '.join(row) + ' |')


if __name__ == '__main__':
    main()

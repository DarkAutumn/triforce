"""PPOPrep205: an arm's rooms, NEW's chains against BASE's on the same seeds. For each scope: the runs finished and
the hearts lost a run, paired by seed (NEW − BASE ± SE over the seeds both played); where the failed runs end (room,
family, outcome); and each named room's visits, deaths and other failures by the bag it was entered with (bombs on
arrival 0 / 1-3 / 4+) and by hearts on arrival (< 4, 4-6.5, 7+). Works on any chain: the saved-state scopes, the
fresh-arrival scopes (`post-d2-arrivals`) and the door reads (`door-5_24e-arrivals`). A door read starts each seed
from the same arrival for NEW and BASE, so its finished runs are also paired within each band of the bombs that
arrival held (D0 against D at 5x24 with 0-3 bombs). Beside s2's paired.py and rooms.py.

A prefix reads PREFIX-<scope>.jsonl (as paired.py)."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('new')
p.add_argument('base')
p.add_argument('--rooms', nargs='+', required=True)
p.add_argument('--scopes', nargs='+', default=['post-d2', 'd5', 'post-d5', 'd7', 'd8', 'd3', 'route-po'])
a = p.parse_args()
tag = lambda v: f"{v['level']}x{int(v['room'], 16):02x}"
BOMBS = (('0', 0, 0), ('1-3', 1, 3), ('4+', 4, 99))
HEARTS = (('<4', 0, 3.99), ('4-6.5', 4, 6.5), ('7+', 7, 99))


def load(prefix, scope):
    path = Path(f'{prefix}-{scope}.jsonl')
    return [json.loads(x) for x in open(path, encoding='utf-8')] if path.is_file() else None


def band(value, bands):
    return next(name for name, lo, hi in bands if lo <= value <= hi)


def lost(run):
    """Hearts lost over the run's visits (in − out + healed, each visit at least 0: paired.py's)."""
    return sum(max(0.0, v['health_in'] - v['health_out'] + (v.get('hearts_healed') or 0)) for v in run['rooms'])


def paired(new, base, value):
    """NEW − BASE of ``value`` over the seeds both played: (mean, SE, n)."""
    b = {r['seed']: value(r) for r in base}
    d = [value(r) - b[r['seed']] for r in new if r['seed'] in b]
    if len(d) < 2:
        return 0.0, float('nan'), len(d)
    mean = sum(d) / len(d)
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1))
    return mean, sd / math.sqrt(len(d)), len(d)


def tally(runs):
    """(enders, {room: {('bombs'|'hearts', band): [visits, deaths, other failures]}})"""
    enders, rooms = Counter(), {}
    for run in runs:
        last = run['rooms'][-1]
        if run['result'] != 'success':
            enders[(tag(last), last['specialist'], last['outcome'])] += 1
        for v in run['rooms']:
            room = tag(v)
            if room not in a.rooms:
                continue
            ended = v is last and run['result'] != 'success'
            died = ended and 'died' in (run.get('reason') or '')
            for kind, value, bands in (('bombs', v['bombs_in'], BOMBS), ('hearts', v['health_in'], HEARTS)):
                cell = rooms.setdefault(room, {}).setdefault((kind, band(value, bands)), [0, 0, 0])
                cell[0] += 1
                cell[1] += died
                cell[2] += ended and not died
    return enders, rooms


for scope in a.scopes:
    new, base = load(a.new, scope), load(a.base, scope)
    if new is None or base is None:
        print(f"## {scope}: {'NEW' if new is None else 'BASE'} has no chain\n")
        continue
    (en, rn), (eb, rb) = tally(new), tally(base)
    wins = lambda runs: sum(r['result'] == 'success' for r in runs)
    dw, sw, n = paired(new, base, lambda r: 100.0 * (r['result'] == 'success'))
    dh, sh, _ = paired(new, base, lost)
    print(f"## {scope}: NEW {wins(new)}/{len(new)}, BASE {wins(base)}/{len(base)}; paired over {n} seeds: "
          f"finished {dw:+.1f} ± {sw:.1f} points ({dw / sw if sw else 0:+.1f} SE), "
          f"hearts lost a run {dh:+.2f} ± {sh:.2f} ({dh / sh if sh else 0:+.1f} SE)\n")
    if scope.startswith('door-'):   # the door's first visit, paired: its bombs taken (W at 5x65), its wrong exits (K)
        for what, value in (('finished', lambda r: 100.0 * (r['result'] == 'success')),
                            ('first visit picked up bombs', lambda r: 100.0 * ((r['rooms'][0].get('bomb_picked_up')
                                                                                or 0) > 0)),
                            ('first visit left by a wrong exit', lambda r: 100.0 * (r['rooms'][0]['outcome']
                                                                                    == 'exit-wrong'))):
            d, s, k = paired(new, base, value)
            share = lambda runs: sum(value(r) for r in runs) / max(1, len(runs))
            print(f"- {what}: NEW {share(new):.1f}%, BASE {share(base):.1f}%, paired {d:+.1f} ± {s:.1f} points"
                  f" ({d / s if s else 0:+.1f} SE)")
        for name, lo, hi in BOMBS:
            seeds = {r['seed'] for r in base if lo <= r['rooms'][0]['bombs_in'] <= hi}
            d, s, k = paired([r for r in new if r['seed'] in seeds], base, lambda r: 100.0 * (r['result'] == 'success'))
            print(f"- entered with {name} bombs: {k} seeds, finished {d:+.1f} ± {s:.1f} points")
        print()
    print("| ends in | family | outcome | NEW | BASE |\n|---|---|---|---:|---:|")
    for key in sorted(set(en) | set(eb), key=lambda k: (-en.get(k, 0), -eb.get(k, 0))):
        print(f"| {key[0]} | {key[1]} | {key[2]} | {en.get(key, 0)} | {eb.get(key, 0)} |")
    print("\n| room | entered with | NEW visits / died / other | BASE visits / died / other |\n|---|---|---|---|")
    for room in a.rooms:
        for kind, bands in (('bombs', BOMBS), ('hearts', HEARTS)):
            for name, _, _ in bands:
                x, y = rn.get(room, {}).get((kind, name)), rb.get(room, {}).get((kind, name))
                if x or y:
                    cell = lambda c: '/'.join(map(str, c)) if c else '-'
                    print(f"| {room} | {kind} {name} | {cell(x)} | {cell(y)} |")
    print()

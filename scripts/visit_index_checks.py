"""Checks of `triforce.visit_index`'s criteria against earlier verdicts (VisitIndex, Dec 14).

    python scripts/visit_index_checks.py secondfactor --route-steps ROUTE.json [--jobs 16] [--out FILE.json]
    python scripts/visit_index_checks.py demo-hits SET.jsonl --steps 13,51,202 [--games 100] [--jobs 16]

**secondfactor**: SecondFactorMine's 3:0x59-from-N visits of the landed 2.0.4.0 team
(`~/zelda/research/second-factor-mine/visits.jsonl.gz`, groups "shared 2.0.4.0 official route-po[-fresh]") against
this tool judging the same visits of the same replays with every criterion applied (no fail-early). Those games
were played on 2.0.4.0's route: `ROUTE.json` is that code's route table, written from a checkout at the set's code
(`../triforce-gen51`):

    python -c "import json, yaml; from triforce import _native as N; r = 'd3first'; json.dump({'steps':
        N.route_steps(r), 'stretches': N.route_stretches(r), 'namespace': N.route_namespace(r), 'bomb_rules':
        yaml.safe_load(open('triforce/routes.yaml'))['bomb_rules'][r]}, open('ROUTE.json', 'w'))"

Compared, visit by visit: SecondFactor's (a) no hit (from the replay where it read one, else the record), (b)
cleared and left S with nothing cheated and no clip, and the drop half of (c) (no drop left or expired while the bag
leaves below 8), against this tool's damage, exit + cleared, and bomb-drop verdicts.

**demo-hits**: `scripts/demo_hits.py`'s rule (a rise of Link's invincibility timer to 24 or less that then falls,
the clock off on either side) applied to the rows a demonstration file would hold for each visit of `--steps`: the
RAM at each of the visit's decisions (`obs/link` invincibility = timer / 32, `obs/room_state` clock_active), plus a
fall of health between two decisions (r59_ow_hits `hurt`), against this tool's damage verdict for the same visits.
"""

import argparse
import gzip
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# pylint: disable=wrong-import-position
import demo_hits                                         # noqa: E402
from triforce import _native, visit_index as V           # noqa: E402

SF = Path.home() / 'zelda/research/second-factor-mine/visits.jsonl.gz'
SHARED = Path.home() / 'triforce-shared/replays/2.0.4.0/1000'
SF_SETS = {'route-po': 'shared 2.0.4.0 official route-po', 'route-po-fresh': 'shared 2.0.4.0 official route-po-fresh'}
SF_STEP = 13        # 3:0x59 from N on 2.0.4.0's route


_CACHE: dict = {}


def _game(records, replays, route_steps, seed):
    """The set, route and run of a seed, each set's records read once a worker."""
    if records not in _CACHE:
        files = V.SetFiles(records, replays)
        _CACHE[records] = (files, V.Route(files.route, route_steps), {int(r['seed']): r for r in files.runs()})
    files, route, runs = _CACHE[records]
    return files, route, runs[seed]


def _judge(task):
    records, replays, route_steps, seed, steps = task
    files, route, run = _game(records, replays, route_steps, seed)
    _, summary, _ = V.judge_game(files, route, run, [], None, only_steps=set(steps), fail_early=False)
    return seed, summary


def secondfactor(args) -> dict:
    sf = {}
    with gzip.open(SF, 'rt') as f:
        for line in f:
            v = json.loads(line)
            for name, group in SF_SETS.items():
                if v['group'] == group:
                    sf[(name, v['seed'], v['room_index'])] = v
    tasks = []
    for name in SF_SETS:
        records = SHARED / 'chains' / f'{name}.jsonl'
        for run in V.SetFiles(records, SHARED / name).runs():
            tasks.append((str(records), str(SHARED / name), args.route_steps, int(run['seed']), [SF_STEP]))
    mine = {}
    with Pool(args.jobs) as pool:
        for (records, _, _, _, _), (seed, summary) in zip(tasks, pool.imap(_judge, tasks, chunksize=4)):
            name = Path(records).stem
            for s in summary:
                mine.setdefault((name, seed), []).append(s)
    table = Counter()
    disagree = []
    for key, theirs in sorted(sf.items()):
        # SecondFactor took the visit whose previous room is 3:0x49: the same room index of the replay
        visits = [s for s in mine.get(key[:2]) or [] if s['index'] == theirs['room_index']]
        if not visits:
            table['not judged here'] += 1
            continue
        s = visits[0]
        reasons = {f[1] for f in s['fails']}
        crits = {f[0] for f in s['fails']}
        conf = theirs.get('confirm') or {}
        sf_a = (conf.get('health_falls') == 0 and conf.get('invinc_rises') == 0) if conf else theirs['crit_a']
        sf_b = theirs['crit_b']
        sf_drops = theirs['bomb_drops'] == theirs['bomb_drops_taken'] or theirs['bombs_out'] >= 8
        pairs = {'damage (a)': (sf_a, 'damage' not in crits),
                 'cleared, left S (b)': (sf_b, not ({'exit', 'cleared'} & crits)),
                 'bomb drops (c, drops)': (sf_drops, 'bomb-drop' not in reasons)}
        for name, (a, b) in pairs.items():
            table[(name, a, b)] += 1
            if a != b and len(disagree) < 60:
                disagree.append({'set': key[0], 'seed': key[1], 'criterion': name, 'secondfactor': a, 'here': b,
                                 'fails': s['fails'], 'sf': {k: theirs[k] for k in (
                                     'frames', 'hits', 'bombs_in', 'bombs_out', 'bomb_drops', 'bomb_drops_taken',
                                     'outcome')}, 'sf_replay': conf or None})
        table[('all three', all(a for a, _ in pairs.values()), all(b for _, b in pairs.values()))] += 1
    return {'table': {str(k): v for k, v in table.items()}, 'disagree': disagree, 'visits': len(sf)}


def _decision_rows(task):
    records, replays, route_steps, seed, steps = task
    files, route, run = _game(records, replays, route_steps, seed)
    _, summary, _ = V.judge_game(files, route, run, [], None, only_steps=set(steps), fail_early=False)
    data = files.replay(seed).read_bytes()
    replay = _native.Replay(data)
    rooms = [e for e in replay.events() if e['type'] == 'room']
    ends = [e['frame'] for e in replay.events() if e['type'] == 'visit']
    dframes = np.asarray(replay.decisions()['frame'])
    windows = {s['index']: (rooms[s['index']]['frame'], ends[s['index']]) for s in summary}
    player = _native.ReplayPlayer(data)
    out = []
    for s in summary:
        lo, hi = windows[s['index']]
        frames = [int(f) for f in dframes[(dframes >= lo) & (dframes < hi)]] + [hi]
        timer, clock, hearts = [], [], []
        for f in frames:
            if player.frame < f:
                player.step(f - player.frame)
            ram = player.ram().tobytes()
            timer.append(ram[V.INVINCIBLE])
            clock.append(ram[V.INV_CLOCK])
            hearts.append(V.health(ram))
        n = len(frames)
        z = {'obs/link': np.zeros((n, len(_native.LINK_FEATURES)), np.float32),
             'obs/history': np.ones((n, len(_native.HISTORY_FEATURES)), np.float32),
             'obs/room_state': np.zeros((n, len(_native.ROOM_STATE_FEATURES)), np.float32)}
        z['obs/link'][:, demo_hits.INV] = np.minimum(np.asarray(timer) / 32.0, 1.0)
        z['obs/history'][:, demo_hits.DMG] = 0.0
        z['obs/history'][0, 0] = 0.0
        z['obs/room_state'][:, demo_hits.CLOCK] = np.asarray(clock) > 0
        inv, _, _ = demo_hits.hit_rows(z)
        fell = any(b < a for a, b in zip(hearts, hearts[1:]))
        mine = any(f[0] == 'damage' for f in s['fails'])
        out.append({'seed': seed, 'step': s['step'], 'demo_hits_rows': len(inv), 'health_fell': fell,
                    'demo_hits': bool(len(inv)) or fell, 'here': mine,
                    'detail': [f[2] for f in s['fails'] if f[0] == 'damage'][:1]})
    return out


def demo_hits_check(args) -> dict:
    files = V.SetFiles(args.set)
    seeds = sorted(int(r['seed']) for r in files.runs())[:args.games]
    steps = [int(s) for s in args.steps.split(',')]
    tasks = [(str(files.records), str(files.replays), args.route_steps, s, steps) for s in seeds]
    rows = []
    with Pool(args.jobs) as pool:
        for got in pool.imap(_decision_rows, tasks):
            rows.extend(got)
    table = Counter((r['step'], r['demo_hits'], r['here']) for r in rows)
    return {'table': {str(k): v for k, v in sorted(table.items())}, 'disagree': [r for r in rows
                                                                                 if r['demo_hits'] != r['here']]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    a = sub.add_parser('secondfactor')
    a.add_argument('--route-steps', required=True)
    b = sub.add_parser('demo-hits')
    b.add_argument('set')
    b.add_argument('--steps', required=True)
    b.add_argument('--games', type=int, default=100)
    b.add_argument('--route-steps', default=None)
    for p in (a, b):
        p.add_argument('--jobs', type=int, default=16)
        p.add_argument('--out', default=None)
    args = parser.parse_args(argv)
    result = secondfactor(args) if args.command == 'secondfactor' else demo_hits_check(args)
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    print(json.dumps(result['table'], indent=1))
    print(f"{len(result['disagree'])} disagreements" + (f' (written to {args.out})' if args.out else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())

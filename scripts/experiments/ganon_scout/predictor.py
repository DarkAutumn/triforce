"""How well a player-knowable predictor of Ganon tracks him while he is invisible (GanonScout, Dec 8; backlog
"Ganon's hidden position and heading reach the network"). The predictor is `zelda::watch::GanonMemory` (where he
was last drawn, his rule: a pixel a frame and a turn toward Link every 64 hidden frames on alternating axes, aligned
to a square, reversed off walls; a fireball born 4 px right of him; the parity rule for where he jumps after a hit).

Over real fights: every 9x42 visit of 2.0.3.0's official whole-game replays (`route-po-fresh`, seeds 1000-1999, and
`route-po`, seeds 0-999), played by the replay's own buttons from a few frames before the room's entry, each frame fed
to a `triforce._native.Watch`. On every frame of the fight with Ganon blue and invisible (his timer 0, not dying) the
estimate is compared with his RAM position. A sword stab aimed at the estimate's middle hits him when the error is
under the stab's box (asm:Collision_CheckStabVsMonster: 12 px across Link's facing, 16 along it): reported both
ways, and "hit either way" as the error under 12 on both axes.

    predictor.py [--sets route-po-fresh,route-po] [--limit N] [--out DIR]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from triforce import _native as n, jobs

ROOT = Path.home() / 'triforce-shared/replays/2.0.3.0/1000'
OUT = Path(__file__).resolve().parents[3] / 'target/ganon-scout/predictor'

# RAM (CPU addresses).
OBJ_TYPE, OBJ_X, OBJ_Y, OBJ_DIR, OBJ_STATE, OBJ_TIMER = 0x34F, 0x70, 0x84, 0x98, 0xAC, 0x28
FRAME_COUNTER, GAME_MODE, ROOM_ID, CUR_LEVEL = 0x15, 0x12, 0xEB, 0x10
GANON_SCENE_PHASE, GANON_DYING = 0x445, 0x42C
GANON, SLOT = 0x3E, 1
START_XS = (0x30, 0xB0)
LEAD_IN = 8           # frames fed before the room event (the watch sees Ganon's slot made)


def visits(set_name, limit):
    """(seed, replay path) of every run of the set that entered 9x42."""
    rows = [json.loads(line) for line in open(ROOT / 'chains' / f'{set_name}.jsonl')]
    out = []
    for r in rows:
        if any(x['level'] == 9 and x['room'] == '0x42' for x in r['rooms']):
            path = next((ROOT / set_name).glob(f"{r['seed']:08d}-*.tfreplay"))
            out.append((r['seed'], path))
    return out[:limit] if limit else out


def fight(path):
    """Per frame of the 9x42 visit: the error rows and the jump checks of one replay (a whole game: from a few frames
    before its 9x42 room event; an episode from a 9x42 arrival, which has none: from its first frame)."""
    data = path.read_bytes()
    replay = n.Replay(data)
    entry = next((e['frame'] for e in replay.events() if e['type'] == 'room' and e['level'] == 9 and e['room'] == 0x42),
                 None)
    if entry is None and replay.source.get('kind') == 'power-on':
        return None
    player = n.ReplayPlayer(data, None)
    if entry is not None:
        player.seek(max(0, entry - LEAD_IN))
    watch = n.Watch()
    rows, jumps, hits = [], [], 0
    prev_timer, prev_state = 0, 0
    entered = False
    while player.step(1, False):
        ram = np.asarray(player.ram())
        watch.frame(ram[None, :])
        mode, level, room = ram[GAME_MODE], ram[CUR_LEVEL], ram[ROOM_ID] & 0x7F
        here = level == 9 and room == 0x42
        if here:
            entered = True
        elif entered:
            break
        if not here or ram[OBJ_TYPE + SLOT] != GANON or ram[GANON_SCENE_PHASE] < 2:
            continue
        g = watch.ganon()
        timer, state = int(ram[OBJ_TIMER + SLOT]), int(ram[OBJ_STATE + SLOT])
        tx, ty = int(ram[OBJ_X + SLOT]), int(ram[OBJ_Y + SLOT])
        if timer == 0x40 and prev_timer != 0x40:
            hits += 1
        if timer == 1 and prev_timer != 1:
            jumps.append({'fc': int(ram[FRAME_COUNTER]), 'x': tx, 'predicted': START_XS[ram[FRAME_COUNTER] & 1],
                          'estimate': g[0] if g else None})
        hidden = state == 0 and timer == 0 and ram[GANON_DYING + SLOT] == 0 and mode == 5
        if hidden and g is not None:
            ex, ey = g[0] - tx, g[1] - ty
            rows.append((ex, ey, g[4], g[5], int(ram[OBJ_DIR + SLOT]) == g[2]))
        prev_timer, prev_state = timer, state
    return {'entry': entry, 'rows': rows, 'jumps': jumps, 'hits': hits,
            'corrections': watch.ganon()[5] if watch.ganon() else None}


def summary(rows):
    if not rows:
        return {}
    e = np.array([(r[0], r[1]) for r in rows], dtype=np.int32)
    cheb = np.abs(e).max(axis=1)
    manh = np.abs(e).sum(axis=1)
    ax, ay = np.abs(e[:, 0]), np.abs(e[:, 1])
    return {
        'frames': int(len(rows)),
        'exact': float((cheb == 0).mean()),
        'cheb_le': {k: float((cheb <= k).mean()) for k in (1, 2, 4, 8, 12, 16, 32)},
        'cheb_mean': float(cheb.mean()), 'cheb_p50': float(np.median(cheb)), 'cheb_p95': float(np.percentile(cheb, 95)),
        'cheb_p99': float(np.percentile(cheb, 99)), 'cheb_max': int(cheb.max()),
        'manhattan_mean': float(manh.mean()),
        'stab_hits_horizontal': float(((ax < 16) & (ay < 12)).mean()),
        'stab_hits_vertical': float(((ax < 12) & (ay < 16)).mean()),
        'stab_hits_either_way': float(((ax < 12) & (ay < 12)).mean()),
        'heading_right': float(np.mean([r[4] for r in rows])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', default='route-po-fresh,route-po',
                    help="2.0.3.0's official whole-game sets (empty: none)")
    ap.add_argument('--dirs', nargs='*', default=[],
                    help="folders of replays from a 9x42 arrival (an evaluation's --replays): every 9x42 fight in them")
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    jobs.require_job()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    sources = [(s, visits(s, a.limit)) for s in a.sets.split(',') if s]
    sources += [(Path(d).name, [(int(p.stem.split('-')[0]), p) for p in sorted(Path(d).glob('*.tfreplay'))][:a.limit or None])
                for d in a.dirs]
    for set_name, todo in sources:
        all_rows, per_fight, jump_ok, jump_n = [], [], 0, 0
        for k, (seed, path) in enumerate(todo):
            f = fight(path)
            jobs.progress(k + 1, len(todo), 'fights', label=set_name)
            if f is None or not f['rows']:
                continue        # no fight of his in it (an episode of 9x32), or none with him invisible
            s = summary(f['rows'])
            per_fight.append({'seed': seed, 'replay': path.name, 'hits': f['hits'], 'corrections': f['corrections'],
                              'jumps': f['jumps'], **s})
            all_rows.extend(f['rows'])
            jump_n += len(f['jumps'])
            jump_ok += sum(j['x'] == j['predicted'] for j in f['jumps'])
            print(seed, path.name, f['hits'], 'hits', s.get('frames'), 'hidden frames', 'exact', s.get('exact'),
                  'max', s.get('cheb_max'), 'corrections', f['corrections'], flush=True)
        (out / f'{set_name}.fights.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in per_fight))
        worst = sorted(per_fight, key=lambda x: -x.get('cheb_max', 0))[:10]
        report[set_name] = {
            'fights': len(per_fight), 'jumps': jump_n, 'jumps_parity_right': jump_ok,
            'corrections': int(sum(x['corrections'] or 0 for x in per_fight)),
            'fights_exact_throughout': sum(1 for x in per_fight if x.get('cheb_max', 0) == 0),
            **summary(all_rows),
            'worst': [{k: w[k] for k in ('seed', 'replay', 'cheb_max', 'frames', 'corrections')} for w in worst],
        }
    (out / 'summary.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    sys.exit(main())

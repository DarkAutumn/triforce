"""Writes the recorded cases `tests/test_visit_index.py` judges: one room visit each, cut from 2.0.4.0's no-pickup
whole games (`target/nopickup/sets/route-po` of `../triforce-gen55`, Dec 14) as a replay that starts at the visit's
first frame of control (its embedded state) and ends at its VISIT event, with the route step it plays (and the next,
re-indexed 0 and 1) and the fields of its record the criteria read.

`mined`: the cases the demonstration converter (`visit_index.convert_visit`) plays, each a visit of the N=150 sample
(`route-po+fresh.sample-150.jsonl`): `mined-<name>.tfreplay` cut from the visit's entry state to its VISIT event
(every stream kept), `mined-<name>.state` its entry state from the index, and `mined-<name>.json` its sample row
with the frames, the state and its index among the cut's visits made the cut's.

    python tests/fixtures/visit_index/make_fixtures.py [SET.jsonl [CASE ...]]
    python tests/fixtures/visit_index/make_fixtures.py mined [CASE ...]
"""

import json
import sys
from pathlib import Path

from triforce import _native
from triforce.visit_index import route_bomb_rules

HERE = Path(__file__).resolve().parent
SET = Path.home() / 'git/triforce-gen55/target/nopickup/sets/route-po.jsonl'
SAMPLE = SET.parent / 'route-po+fresh.sample-150.jsonl'
RECORD_KEYS = ('index', 'step', 'level', 'room', 'in_cave', 'specialist', 'outcome', 'frames', 'health_in',
               'health_out', 'max_health', 'bombs_in', 'bombs_out', 'keys_in', 'keys_out', 'route_bombs_in', 'hits',
               'clips_allowed', 'clip_done', 'goal_alive_out', 'kills', 'cheated_bombs', 'cheated_keys',
               'cheated_rupees', 'bubble_touches')
# name: (seed, route step, what the visit holds)
CASES = {
    'hidden-hit': (10, 51, "4x13: Gleeok's hit with no health lost as the game shows it (the partial heart $FF -> $9F)"),
    'wasted-key': (63, 13, "3x59 from N: a key spent on the locked E door (the step leaves S)"),
    'bomb-drop-left': (16, 100, "2x3e: a bomb drop 4 tiles away left in the room with the bag at 1 of 8"),
    'fairy-skipped-full': (69, 101, "2x2e: a fairy not taken, a heart taken, Link leaves at full health"),
    'fairy-skipped-hurt': (6, 101, "2x2e: a fairy left to expire, Link leaves at 5.5 of 7"),
    'bomb-treasure-left': (14, 19, "3x5b: the room's bombs left with 3 in and the bag at 6 of 8"),
    'whirlwind': (0, 145, "0x0b: the whirlwind's pickup raises the timer: no hit"),
    'bubble': (0, 38, "4x32: two Bubble touches: no hit"),
    'zora-left': (0, 57, "0x47 (clear: true): the river's Zora alive at the exit"),
    'key-on-exit': (0, 17, "3x59 from S: a key spent on the locked E door, the step's exit"),
    'refused-taken': (6, 124, "5x65 heading W (treasure: refuse): the room's four bombs taken (criteria version 3)"),
    'refused-left': (142, 124, "5x65 heading W (treasure: refuse): the room's bombs left"),
}

# name: (set, seed, route step, what the visit holds)
MINED = {
    'bubble': ('route-po', 350, 38, "4x32 W->cave: a Bubble's touch, 78 decisions, converted whole"),
    'start': ('route-po', 4, 0, "0x77 from the game's start: converted from the replay's machine 2 frames before "
                                "the chain's first decision (the index's state decides a frame early)"),
    'take-any': ('route-po-fresh', 1988, 187, "0x2f's take-any cave from S: today's env enters it with another "
                                              "machine than the chain did (RNG, object slots)"),
}


def main(path=SET, *names) -> None:
    runs = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            runs[r['seed']] = r
    steps = _native.route_steps('d3first')
    replays = Path(path).parent / 'replays' / Path(path).stem
    for name, (seed, step, about) in CASES.items():
        if names and name not in names:
            continue
        run = runs[seed]
        data = next(replays.glob(f'{seed:08d}-*.tfreplay')).read_bytes()
        replay = _native.Replay(data)
        rooms = [e for e in replay.events() if e['type'] == 'room']
        ends = [e['frame'] for e in replay.events() if e['type'] == 'visit']
        index = next(i for i, v in enumerate(run['rooms']) if v['step'] == step)
        lo, hi = rooms[index]['frame'], ends[index]
        start, _ = _native.replay_cut_states(data, [lo])[lo]
        clip = _native.replay_rewrite(data, windows=[{'from': lo, 'to': hi, 'start': start}], watch=True)
        (HERE / f'{name}.tfreplay').write_bytes(bytes(clip))
        route = [dict(steps[step], index=0), dict(steps[step + 1], index=1)]
        record = {k: run['rooms'][index].get(k) for k in RECORD_KEYS}
        (HERE / f'{name}.json').write_text(json.dumps({
            'about': about, 'seed': seed, 'route_step': step, 'frames': hi - lo, 'source': f'{Path(path).stem} seed '
            f'{seed} visit {index}, frames {lo}-{hi}', 'route': {'steps': route, 'namespace': 'd3first',
                                                                 'bomb_rules': route_bomb_rules('d3first')},
            'record': {**record, 'step': 0}}, indent=1))
        print(name, hi - lo, 'frames')


def mined(*names) -> None:
    rows = [json.loads(line) for line in SAMPLE.read_text().splitlines()[1:]]
    for name, (stem, seed, step, about) in MINED.items():
        if names and name not in names:
            continue
        row = next(r for r in rows if (r['set'], r['seed'], r['step']) == (stem, seed, step))
        data = (SAMPLE.parent / row['replay']).read_bytes()
        lo, hi = row['state']['frame'], row['frame_out'] + 1
        start, _ = _native.replay_cut_states(data, [lo])[lo]
        clip = _native.replay_rewrite(data, windows=[{'from': lo, 'to': hi, 'start': start}])
        (HERE / f'mined-{name}.tfreplay').write_bytes(bytes(clip))
        state = Path(row['state']['path'])
        state = state if state.is_absolute() else SAMPLE.parent / state
        (HERE / f'mined-{name}.state').write_bytes(state.read_bytes())
        visits = [e['frame'] for e in _native.Replay(bytes(clip)).events() if e['type'] == 'visit']
        row = {**row, 'about': about, 'replay': f'mined-{name}.tfreplay', 'frame_in': row['frame_in'] - lo,
               'frame_out': row['frame_out'] - lo, 'index': visits.index(row['frame_out'] - lo),
               'state': {'frame': 0, 'path': f'mined-{name}.state', 'harvest': False}}
        (HERE / f'mined-{name}.json').write_text(json.dumps(row, indent=1))
        print(name, hi - lo, 'frames')


if __name__ == '__main__':
    if sys.argv[1:2] == ['mined']:
        mined(*sys.argv[2:])
    else:
        main(*sys.argv[1:])

"""Writes the recorded visits `tests/test_demo_rewrite.py` plays: visits of 2.0.4.0's no-pickup N=150 sample
(`route-po+fresh.sample-150.jsonl` of `../triforce-gen55`, Dec 14), found by scanning them as the rewrite's scan does
(`demo_rewrite.scan_visit`). Each case is `<name>.state` (the visit's entry state from the index) and `<name>.json`:
its sample row (the state named beside it), the part of its replay `visit_index.play_recorded` reads (its decisions'
frames and actions, the action table, its visit's record) and the decisions the tests play with what this code found
there (the tests check it still finds it):

- `plain-wrong`: a plain swing where a split hits two (2.0.4.0 never split), and a split at that decision that is not
  two-sided;
- `all-right`: a visit whose recorded swings are all right, one of them with fewer than two monsters in the room;
- `beams`: a decision with BEAMS offered where a BEAMS split is two-sided and the recorded plain swing wrong;
- `missed-bomb`: a bomb laid whose look-ahead credits nothing and whose blast hurt nothing (the bomb check fails it);
- `spoiled-bomb`: a sword swing that spoiled a live bomb (the record names it, the spoil check fails it before it
  is played);
- `wall-bomb`: a bomb at a wall-fight room's route wall (1x53, 9x56) that opened it: a hit, no defect;
- `wall-exit`: a bomb at a route wall (4x21, 9x06) whose hole Link walks through in the step its wall opens (the
  record sees the opening from the room he leaves by): a hit, no defect;
- `dodongo-bomb`: Dodongo's room 2x0e, a bomb he was stunned by (its blast or clouds) or swallowed: a hit, no
  defect, though the blast hurt nothing;
- `dodongo-miss`: 2x0e, a bomb he walked away from (the record's miss), which the bomb check, playing it to its end
  with no input, fails before it is laid.

    python tests/fixtures/demo_rewrite/make_fixtures.py [--sample FILE] [CASE ...]   # a job: triforce job run ... --

The Dodongo's two come from the demonstration rewrite's smoke sample (`--sample`, 2.0.4.0's first 25 + 25 games,
every visit): the N=150 sample's 2x0e visits hold no bomb the Dodongo took that its blast didn't also hurt.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

from triforce import jobs, demo_rewrite as S, visit_index as V

HERE = Path(__file__).resolve().parent
SAMPLE = Path.home() / 'git/triforce-gen55/target/nopickup/sets/route-po+fresh.sample-150.jsonl'
SWING_ROOMS = ('5x65', '5x47', '5x26', '5x66', '3x59', '1x53', '2x1e', '7x1b')
BOMB_ROOMS = ('1x53', '9x56', '4x21', '9x06', '2x0e', '5x05', '3x59', '8x5e', '8x3e', '4x31', '4x32', '3x5a', '5x66',
              '4x12', '1x35')
BOMB_CASES = {'missed-bomb', 'spoiled-bomb', 'wall-bomb', 'wall-exit', 'dodongo-bomb', 'dodongo-miss'}
CASES = ('plain-wrong', 'all-right', 'beams', 'missed-bomb', 'spoiled-bomb', 'wall-bomb', 'wall-exit', 'dodongo-bomb',
         'dodongo-miss')


def judged_visit(row, replay, game, links) -> list:
    """Every recorded swing of the visit judged: [(k, text, judgement)]; None when the visit doesn't play."""
    out = []

    def judge(env, k, text, frame):
        if S.swing(text):
            out.append((k, text, env.judge_swing(text)))
    try:
        V.play_recorded(row, 'd3first', replay, game, links, check_ram=False, on_decision=judge)
    except V.Dropped:
        return None
    return out


def at(row, replay, game, links, k: int):
    """The env at decision ``k`` of the visit (its recorded actions played to there)."""
    return V.play_recorded(row, 'd3first', replay, game, links, check_ram=False, stop=k).env


def write(name: str, row: dict, replay: dict, notes: dict) -> None:
    lo, hi = (int(x) for x in V.np.searchsorted(replay['frames'], [row['frame_in'], row['frame_out']]))
    state = Path(row['state']['path'])
    state = state if state.is_absolute() else replay['set_dir'] / state
    shutil.copyfile(state, HERE / f'{name}.state')
    visits = [None] * (row['index'] + 1)
    visits[row['index']] = replay['visits'][row['index']]
    case = {'row': {**row, 'state': {**row['state'], 'path': f'{name}.state'}},
            'replay': {'frames': [int(f) for f in replay['frames'][lo:hi]],
                       'actions': [[int(x) for x in a] for a in replay['actions'][lo:hi]],
                       'table': replay['table'], 'timing': replay['timing'], 'visits': visits},
            **notes}
    (HERE / f'{name}.json').write_text(json.dumps(case, indent=1) + '\n')
    print(f"{name}: {row['set']} seed {row['seed']} step {row['step']} {row['room']}: {notes}", flush=True)


def swing_cases(wanted: set, row, replay, game, links) -> None:
    swings = judged_visit(row, replay, game, links)
    if not swings:
        return
    wrong = [(k, t, j) for k, t, j in swings if j and j['wrong']]
    if 'all-right' in wanted and not wrong:
        single = next(((k, t) for k, t, j in swings if j and j['why'] == 'fewer-than-two'), None)
        if single is not None:
            k, taken = single
            kind, d = taken.split()[:2]
            split = at(row, replay, game, links, k).judge_swing(f'{kind} {d} SPLIT')
            if split and split['why'] == 'split-one-sided':
                wanted.discard('all-right')
                write('all-right', row, replay, {'single': {'k': k, 'taken': taken, 'split_right': split['right']}})
    for k, taken, j in wrong:
        if 'beams' in wanted and 'BEAMS' in j['right'] and j['why'] == 'plain-where-split-hits-two':
            wanted.discard('beams')
            write('beams', row, replay, {'beams': {'k': k, 'taken': taken, 'split': j['right']}})
        elif 'plain-wrong' in wanted and j['why'] == 'plain-where-split-hits-two' and 'SWORD' in j['right']:
            others = [t['action'] for t in j['tries'] if t['sides'] is not None
                      and not (t['sides'] == (True, True) and len(t['hit']) >= 2)]
            for other in others:
                o = at(row, replay, game, links, k).judge_swing(other)
                if o and o['why'] == 'split-where-another-hits-two':
                    wanted.discard('plain-wrong')
                    write('plain-wrong', row, replay,
                          {'wrong': {'k': k, 'taken': taken, 'right': j['right'], 'one_sided_split': other,
                                     'one_sided_right': o['right']}})
                    break


def bomb_cases(wanted: set, row, replay, game, links) -> None:
    try:
        record, _ = S.scan_visit(row, 'd3first', replay, game, links, S.Aids())
    except Exception as error:                               # noqa: BLE001  a visit that doesn't play is no case
        print(f"{S.visit_key(row)}: {type(error).__name__}: {error}", file=sys.stderr)
        return
    if record['status'] != 'ok':
        return
    defects = record['defects']
    texts = [V.action_text(replay['table'], a) for a in replay['actions'][
        int(V.np.searchsorted(replay['frames'], row['frame_in'])):][:row['decisions']]]
    if 'missed-bomb' in wanted and row['room'] != '2x0e':
        for d in (d for d in defects if d['kind'] == 'missed-bomb' and not d['predicted'] and not d['cut_short']):
            check = at(row, replay, game, links, d['k']).check_bomb(texts[d['k']])
            if check is not None and not check['hits']:
                wanted.discard('missed-bomb')
                write('missed-bomb', row, replay, {'missed': {'k': d['k'], 'taken': texts[d['k']], 'check': check}})
                break
    if 'spoiled-bomb' in wanted:
        for d in (d for d in defects if d['kind'] == 'spoiled-bomb' and texts[d['k']].split()[0] == 'SWORD'):
            check = at(row, replay, game, links, d['k']).check_spoil(texts[d['k']])
            if check is not None and check['fails'] and check['why'] == 'spoiled':
                wanted.discard('spoiled-bomb')
                write('spoiled-bomb', row, replay, {'spoiled': {'k': d['k'], 'taken': texts[d['k']],
                                                                'laid': d['laid'], 'check': check}})
                break
    if wanted & {'wall-bomb', 'wall-exit'} and row['room'] in ('1x53', '9x56', '4x21', '9x06'):
        env = V.play_recorded(row, 'd3first', replay, game, links, check_ram=False).env
        for b in (b for b in env.bombs['ended'] if b['wall']):
            if any(d['kind'] == 'missed-bomb' and d['k'] == b['laid'] for d in defects):
                continue
            name = 'wall-exit' if b['cut_short'] else 'wall-bomb'
            if name in wanted and (name == 'wall-exit' or row['room'] in ('1x53', '9x56')):
                wanted.discard(name)
                write(name, row, replay, {'wall': {'k': b['laid'], 'taken': texts[b['laid']], 'hurt': b['hurt'],
                                                   'cut_short': b['cut_short'], 'defects': defects}})
                break
    if 'dodongo-bomb' in wanted and row['room'] == '2x0e':
        env = V.play_recorded(row, 'd3first', replay, game, links, check_ram=False).env
        for b in (b for b in env.bombs['ended'] if b['dodongo'] and not b['hurt']):
            if not any(d['kind'] == 'missed-bomb' and d['k'] == b['laid'] for d in defects):
                wanted.discard('dodongo-bomb')
                write('dodongo-bomb', row, replay, {'dodongo': {'k': b['laid'], 'taken': texts[b['laid']],
                                                                'defects': defects}})
                break
    if 'dodongo-miss' in wanted and row['room'] == '2x0e':
        for d in (d for d in defects if d['kind'] == 'missed-bomb' and not d['predicted'] and not d['cut_short']):
            check = at(row, replay, game, links, d['k']).check_bomb(texts[d['k']])
            if check is not None and not check['hits']:
                wanted.discard('dodongo-miss')
                write('dodongo-miss', row, replay, {'missed': {'k': d['k'], 'taken': texts[d['k']], 'check': check}})
                break


def main(args) -> int:
    jobs.require_job()
    sample = SAMPLE
    if args[:1] == ['--sample']:
        sample, args = Path(args[1]), args[2:]
    names = args
    header, rows = V.read_sample(sample)
    dirs = S.set_dirs(header)
    wanted = set(names or CASES)
    # The cases found in given rooms look only there; the others in every bomb room.
    only = {'wall-bomb': ('1x53', '9x56'), 'wall-exit': ('4x21', '9x06'), 'dodongo-bomb': ('2x0e',),
            'dodongo-miss': ('2x0e',)}
    rooms = set(SWING_ROOMS if wanted & {'plain-wrong', 'all-right', 'beams'} else ()) \
        | {room for case in wanted & BOMB_CASES for room in only.get(case, BOMB_ROOMS)}
    for row in sorted((r for r in rows if r['room'] in rooms), key=lambda r: (r['set'], r['seed'], r['frame_in'])):
        if not wanted:
            break
        replay, game = V.game_replay(dirs[row['set']], row['replay'])
        with tempfile.TemporaryDirectory() as links:
            links = Path(links)
            if row['room'] in SWING_ROOMS and wanted & {'plain-wrong', 'all-right', 'beams'}:
                swing_cases(wanted, row, replay, game, links)
            if row['room'] in BOMB_ROOMS and wanted & BOMB_CASES:
                bomb_cases(wanted, row, replay, game, links)
    if wanted:
        print(f"not found: {', '.join(sorted(wanted))}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

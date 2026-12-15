"""Writes the recorded visits `tests/test_split_corpus.py` judges: visits of 2.0.4.0's no-pickup N=150 sample
(`route-po+fresh.sample-150.jsonl` of `../triforce-gen55`, Dec 14), found by judging every recorded swing as the scan
does (`split_corpus.scan_visit`). Each case is `<name>.state` (the visit's entry state from the index) and
`<name>.json`: its sample row (the state named beside it), the part of its replay `visit_index.play_recorded` reads
(its decisions' frames and actions, the action table, its visit's record) and the decisions the tests judge with what
this code judged there (the tests check the judge still says it):

- `plain-wrong`: a plain swing where a split hits two (2.0.4.0 never split), and a split at that decision that is not
  two-sided;
- `all-right`: a visit whose recorded swings are all right, one of them with fewer than two monsters in the room;
- `beams`: a decision with BEAMS offered where a BEAMS split is two-sided and the recorded plain swing wrong.

    python tests/fixtures/split_corpus/make_fixtures.py [ROOM ...]      # a job: triforce job run ... --
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

from triforce import jobs, split_corpus as S, visit_index as V

HERE = Path(__file__).resolve().parent
SAMPLE = Path.home() / 'git/triforce-gen55/target/nopickup/sets/route-po+fresh.sample-150.jsonl'
ROOMS = ('5x65', '5x47', '5x26', '5x66', '3x59', '1x53', '2x1e', '7x1b')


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


def judge_at(row, replay, game, links, k: int, action: str) -> dict:
    played = V.play_recorded(row, 'd3first', replay, game, links, check_ram=False, stop=k)
    return played.env.judge_swing(action)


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
                       'table': replay['table'], 'visits': visits},
            **notes}
    (HERE / f'{name}.json').write_text(json.dumps(case, indent=1) + '\n')
    print(f"{name}: {row['set']} seed {row['seed']} step {row['step']} {row['room']}: {notes}", flush=True)


def main(rooms) -> int:
    jobs.require_job()
    header, rows = V.read_sample(SAMPLE)
    dirs = S.set_dirs(header)
    wanted = {'plain-wrong', 'all-right', 'beams'}
    for row in sorted((r for r in rows if r['room'] in rooms), key=lambda r: (r['set'], r['seed'], r['frame_in'])):
        if not wanted:
            break
        replay, game = V.game_replay(dirs[row['set']], row['replay'])
        with tempfile.TemporaryDirectory() as links:
            links = Path(links)
            swings = judged_visit(row, replay, game, links)
            if not swings:
                continue
            wrong = [(k, t, j) for k, t, j in swings if j and j['wrong']]
            if 'all-right' in wanted and not wrong:
                single = next(((k, t) for k, t, j in swings if j and j['why'] == 'fewer-than-two'), None)
                if single is not None:
                    k, taken = single
                    kind, d = taken.split()[:2]
                    split = judge_at(row, replay, game, links, k, f'{kind} {d} SPLIT')
                    if split and split['why'] == 'split-one-sided':
                        wanted.discard('all-right')
                        write('all-right', row, replay, {'single': {'k': k, 'taken': taken,
                                                                    'split_right': split['right']}})
            for k, taken, j in wrong:
                if 'beams' in wanted and 'BEAMS' in j['right'] and j['why'] == 'plain-where-split-hits-two':
                    wanted.discard('beams')
                    write('beams', row, replay, {'beams': {'k': k, 'taken': taken, 'split': j['right']}})
                elif 'plain-wrong' in wanted and j['why'] == 'plain-where-split-hits-two' and 'SWORD' in j['right']:
                    others = [t['action'] for t in j['tries'] if t['sides'] is not None
                              and not (t['sides'] == (True, True) and len(t['hit']) >= 2)]
                    for other in others:
                        o = judge_at(row, replay, game, links, k, other)
                        if o and o['why'] == 'split-where-another-hits-two':
                            wanted.discard('plain-wrong')
                            write('plain-wrong', row, replay,
                                  {'wrong': {'k': k, 'taken': taken, 'right': j['right'], 'one_sided_split': other,
                                             'one_sided_right': o['right']}})
                            break
    if wanted:
        print(f"not found in {', '.join(rooms)}: {', '.join(sorted(wanted))}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:] or ROOMS))

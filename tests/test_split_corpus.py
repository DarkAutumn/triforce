"""`triforce.split_corpus` (docs/split-corpus.md): the swing judge on recorded visits of 2.0.4.0's games
(`tests/fixtures/split_corpus/`, `make_fixtures.py`), the rewalk's search on a scripted env, both passes' ledgers,
resume and progress, and the finish's files, parity and gates."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from triforce import split_corpus as S

FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'split_corpus'


# ------------------------------------------------------------------------------------------------ the judge, played

def fixture(name: str):
    """A fixture visit: its sample row (its entry state beside it) and its replay as `play_recorded` reads it."""
    case = json.loads((FIXTURES / f'{name}.json').read_text())
    replay = {**case['replay'], 'set_dir': FIXTURES, 'frames': np.asarray(case['replay']['frames']),
              'actions': np.asarray(case['replay']['actions'])}
    return case, replay


def scanned(name: str, tmp_path) -> dict:
    case, replay = fixture(name)
    record, rows = S.scan_visit(case['row'], 'd3first', replay, None, tmp_path)
    assert record['status'] == 'ok', record
    assert rows['actions'].shape[0] == case['row']['decisions']
    return record


def judged_at(name: str, k: int, action: str, tmp_path) -> dict:
    """``action`` judged at decision ``k`` of a fixture visit (its recorded actions played up to there)."""
    from triforce import visit_index as V
    case, replay = fixture(name)
    played = V.play_recorded(case['row'], 'd3first', replay, None, tmp_path, check_ram=False, stop=k)
    before = bytes(played.env.state.ram)
    judged = played.env.judge_swing(action)
    assert bytes(played.env.state.ram) == before, "judging a swing leaves the episode where it was"
    return judged


def test_a_known_wrong_plain_swing_is_found(tmp_path):
    """2.0.4.0 never split: a plain swing where a split hits two monsters (one each side), found where the fixture's
    notes say, with the split as the right swing."""
    case, _ = fixture('plain-wrong')
    record = scanned('plain-wrong', tmp_path)
    first = record['wrong'][0]
    assert (first['k'], first['taken'], first['why'], first['right']) == \
        (case['wrong']['k'], case['wrong']['taken'], 'plain-where-split-hits-two', case['wrong']['right'])
    assert first['right_hits'] > first['taken_hits'] and first['right_hits'] >= 2


def test_a_known_right_swing_is_not_flagged(tmp_path):
    """A visit whose swings are all right (one monster in reach at a time): nothing flagged, every swing judged."""
    record = scanned('all-right', tmp_path)
    assert record['wrong'] == []
    assert record['swings'] > 0


def test_a_one_sided_split_is_wrong_and_a_two_sided_one_right(tmp_path):
    """At the wrong plain swing's decision: the split that hits both sides is right; a split there that doesn't is
    wrong, put right by a two-sided split."""
    case, _ = fixture('plain-wrong')
    k, right = case['wrong']['k'], case['wrong']['right']
    j = judged_at('plain-wrong', k, right, tmp_path)
    assert j['why'] == 'split-two-sided' and j['taken']['sides'] == (True, True)
    j = judged_at('plain-wrong', k, case['wrong']['one_sided_split'], tmp_path)
    assert j['wrong'] and j['why'] == 'split-where-another-hits-two'
    assert j['right'] == case['wrong']['one_sided_right'] and 'SPLIT' in j['right']


def test_a_split_with_one_monster_is_put_right_as_a_plain_swing(tmp_path):
    """A split where fewer than two monsters are there to hit: wrong, a plain swing of its kind the right one."""
    case, _ = fixture('all-right')
    k, plain = case['single']['k'], case['single']['taken']
    kind, d = plain.split()[:2]
    j = judged_at('all-right', k, f'{kind} {d} SPLIT', tmp_path)
    assert j['wrong'] and j['why'] == 'split-one-sided'
    assert j['right'] == case['single']['split_right']
    assert j['right'].split()[0] == kind and 'SPLIT' not in j['right']


def test_beams(tmp_path):
    """With BEAMS offered (full hearts): the beam's predicted hit counts for the side it leaves toward, so a BEAMS
    split is two-sided where a plain swing hit one, and that swing is wrong with the BEAMS split the right one."""
    case, _ = fixture('beams')
    k = case['beams']['k']
    j = judged_at('beams', k, case['beams']['split'], tmp_path)
    assert j['why'] == 'split-two-sided', j
    assert j['taken']['sides'] == (True, True) and len(j['taken']['hit']) >= 2
    taken = judged_at('beams', k, case['beams']['taken'], tmp_path)
    assert taken['wrong'] and taken['right'] == case['beams']['split']


# ------------------------------------------------------------------------------------------------ the search

KINDS = {'fast': 4, 'slow': 5, 'hurt': 6, 'swing': 2}


class Scripted:
    """An env of three corridor steps: `fast` (10 frames) and `slow` (30) go on, `hurt` costs half a heart, `swing`
    (SWORD) is judged wrong and played as `fast`; the third step on ends the visit."""

    def __init__(self):
        self.s = {'frames': 0, 'health': 3.0, 'done': 0}
        self.judged = 0

    def save(self):
        return dict(self.s)

    def load(self, state):
        self.s = dict(state)

    @property
    def state(self):
        return type('S', (), {'ram': json.dumps(self.s, sort_keys=True).encode()})()

    def judge_swing(self, action):
        self.judged += 1
        return {'wrong': True, 'right': 'MOVE N 16', 'taken': {'frames': 13}, 'tries': [{'frames': 13}]}

    def step(self, action):
        kind = action[0]
        if kind == KINDS['hurt']:
            self.s['health'] -= 0.5
        self.s['frames'] += 30 if kind == KINDS['slow'] else 10
        self.s['done'] += 1
        ended = self.s['done'] >= 3
        info = {'total_frames': self.s['frames'], 'health': self.s['health'],
                'outcome': 'success' if ended else None, 'ending': 'exit' if ended else None}
        return obs(self.s['done']), 1.0 - kind / 10, ended, False, info


def obs(n: int) -> dict:
    return {'o': n, 'action_mask': np.ones(143, bool)}


class Leaning:
    """A student whose most likely action is `slow`, with `fast` and `hurt` close behind (`choose` samples them)."""

    def joint_log_probs(self, obs):
        lp = np.full((1, 352), -np.inf)
        for kind, p in ((KINDS['slow'], 0.5), (KINDS['fast'], 0.25), (KINDS['hurt'], 0.25)):
            lp[0, kind * 32] = np.log(p)
        return lp, np.zeros(1)


KNOBS = {'branches': 8, 'keep': 3, 'restarts': 2, 'patience': 40, 'budget_frames': 20_000, 'wall': 30.0,
         'segment_frames': 480, 'act': 'sample'}


def search(policy, baseline=90, verify=lambda node: None, script=None, **knobs):
    env = Scripted()
    root = S.Node(env.save(), obs(0), 3.0, 0, 0.0, [], None)
    knobs = {**KNOBS, **knobs}
    return S.Search(env, policy, knobs['act'], baseline, knobs, 1, {KINDS['swing']}, verify).run(root, script)


def test_the_search_takes_the_fewest_frames_finisher_and_discards_hit_branches():
    finishers, tally = search(Leaning())
    assert finishers, tally
    assert finishers[0].frames == 30                 # fast three times: the student's greedy line is 90
    assert all(f.frames <= 90 for f in finishers)
    assert tally['hit'] > 0
    for f in finishers:                              # no finisher went through a hurt step
        assert all(a[0] != KINDS['hurt'] for _, a in f.all_rows())


def test_nothing_slower_than_the_baseline_is_kept():
    finishers, tally = search(Leaning(), baseline=25)
    assert finishers == []                           # 30 frames at best
    assert tally['pruned'] > 0
    assert tally['hopeless'] == 1 and tally['passes'] == S.HOPELESS   # every line cut: stopped, budget left
    assert tally['over_budget'] == 0


def test_a_finisher_that_fails_the_criteria_never_bounds_the_search():
    """Every line under 70 frames leaves a drop (say): a valid 70 is still found, the faster ones not kept."""
    def verify(node):
        return None if node.frames >= 70 else {'reason': 'heal-drop'}
    finishers, tally = search(Leaning(), verify=verify)
    assert finishers and finishers[0].frames == 70
    assert tally['unqualified'] > 0 and tally['unqualified:heal-drop'] == tally['unqualified']


class Hurting(Leaning):
    def joint_log_probs(self, obs):
        lp = np.full((1, 352), -np.inf)
        lp[0, KINDS['hurt'] * 32] = 0.0
        return lp, np.zeros(1)


def test_a_segment_all_of_whose_branches_are_hit_is_tried_again_up_to_the_cap():
    finishers, tally = search(Hurting(), budget_frames=20_000)
    assert finishers == []
    assert tally['restarts'] == KNOBS['restarts']
    assert tally['hit'] == tally['branches'] and tally['finish'] == 0
    assert tally['hopeless'] == 1 and tally['over_budget'] == 0


class Swinging(Leaning):
    def joint_log_probs(self, obs):
        lp = np.full((1, 352), -np.inf)
        lp[0, KINDS['swing'] * 32] = 0.0
        return lp, np.zeros(1)


def test_a_wrong_swing_of_the_student_is_put_right_and_ends_the_segment():
    finishers, tally = search(Swinging())
    assert finishers and finishers[0].frames == 30
    rows = finishers[0].all_rows()
    assert [a for _, a in rows] == [(0, 0, 2)] * 3   # MOVE N 16 played and recorded instead of the swing
    assert finishers[0].overridden == 3
    assert tally['survive'] > 0                      # each swing closed a segment
    assert tally['judge-remembered'] > 0             # later passes meet the same states: judged once


def test_the_recorded_tail_is_one_branch_to_the_exit():
    finishers, tally = search(Hurting(), script=[(KINDS['fast'], 0, 0)] * 3, budget_frames=1_000)
    assert tally['tail:finish'] == 1
    assert finishers and finishers[0].frames == 30


# ------------------------------------------------------------------------------------ ledgers, resume, progress

@pytest.fixture
def no_queue(monkeypatch):
    """The passes run in-process (one process), outside the job queue, their progress reports kept."""
    reports = []
    monkeypatch.setattr(S.jobs, 'require_job', lambda: None)
    monkeypatch.setattr(S.jobs, 'progress', lambda done, total=None, unit='runs', label=None, force=False:
                        reports.append((label, done, total, unit)))
    return reports


def games(n: int, visits: int = 2) -> list:
    return [('d3first', '/sets', [{'set': 'po', 'seed': s, 'index': i, 'frame_in': 100 * i, 'room': '5x65',
                                   'step': 124, 'replay': f'{s}.tfreplay', 'specialist': 'gibdo'}
                                  for i in range(visits)]) for s in range(n)]


def fake_scan_game(calls, stop_at=None):
    def scan_game(task):
        _, _, rows, _ = task
        calls.append(rows[0]['seed'])
        if stop_at is not None and len(calls) == stop_at:
            raise S.Stopped('SIGTERM')
        return {'key': S.game_key(rows[0]), 'set': 'po', 'seed': rows[0]['seed'], 'replay': 'r', 'replay_sha1': 'x',
                'rows_file': None, 'seconds': 1.0,
                'visits': [{'step': 124, 'index': r['index'], 'room': '5x65', 'door': '5_65e', 'family': 'gibdo',
                            'frame_in': r['frame_in'], 'status': 'ok', 'baseline': 500, 'swings': 1, 'chances': 1,
                            'wrong': [{'k': 3}] if r['seed'] % 2 == 0 and r['index'] == 0 else []}
                           for r in rows]}
    return scan_game


def scan_args(tmp_path, **kw):
    sample = tmp_path / 'sample.jsonl'
    sample.write_text('{"kind": "visit-sample"}\n')
    args = {'sample': str(sample), 'name': 'c1', 'work': str(tmp_path), 'route': 'd3first', 'jobs': 1,
            'limit': None, 'rooms': None}
    return SimpleNamespace(**{**args, **kw})


def test_a_stopped_scan_goes_on_from_its_ledger_with_the_right_progress(tmp_path, monkeypatch, no_queue):
    monkeypatch.setattr(S, 'sample_tasks', lambda sample, route, rooms=None: games(5))
    calls = []
    monkeypatch.setattr(S, 'scan_game', fake_scan_game(calls, stop_at=3))
    assert S.scan(scan_args(tmp_path)) == 143        # SIGTERM in the third game: two kept
    assert len(S.Ledger(tmp_path / 'c1' / S.SCAN_LEDGER).lines()) == 2
    calls.clear()
    monkeypatch.setattr(S, 'scan_game', fake_scan_game(calls))
    no_queue.clear()
    assert S.scan(scan_args(tmp_path)) == 0
    assert calls == [2, 3, 4]                        # the two done are skipped
    assert no_queue[0] == ('scan', 2, 5, 'replays') and no_queue[-1] == ('scan', 5, 5, 'replays')
    lines = S.Ledger(tmp_path / 'c1' / S.SCAN_LEDGER).lines()
    assert sorted(l['seed'] for l in lines) == [0, 1, 2, 3, 4]


def test_a_dry_run_limits_the_replays_and_a_full_run_finishes_them(tmp_path, monkeypatch, no_queue):
    monkeypatch.setattr(S, 'sample_tasks', lambda sample, route, rooms=None: games(5))
    calls = []
    monkeypatch.setattr(S, 'scan_game', fake_scan_game(calls))
    S.scan(scan_args(tmp_path, limit=2))
    assert calls == [0, 1] and no_queue[-1] == ('scan', 2, 2, 'replays')
    S.scan(scan_args(tmp_path))
    assert calls == [0, 1, 2, 3, 4] and no_queue[-1] == ('scan', 5, 5, 'replays')


def test_a_torn_ledger_line_is_cut_off(tmp_path):
    path = tmp_path / 'l.jsonl'
    path.write_text('{"key": "a"}\n{"key": "b", "vis')
    ledger = S.Ledger(path)
    assert list(ledger.done()) == ['a']
    ledger.append({'key': 'c'})
    assert list(ledger.done()) == ['a', 'c']


def test_the_rewalk_goes_on_from_its_ledger_and_counts_visits(tmp_path, monkeypatch, no_queue):
    monkeypatch.setattr(S, 'sample_tasks', lambda sample, route, rooms=None: games(6))
    monkeypatch.setattr(S, 'scan_game', fake_scan_game([]))
    S.scan(scan_args(tmp_path))
    wrong = S.wrong_visits(tmp_path / 'c1')
    assert [(l['seed'], v['index']) for l, v in wrong] == [(0, 0), (2, 0), (4, 0)]
    sample = [{'set': 'po', 'seed': s, 'index': i, 'replay': f'{s}.tfreplay', 'step': 124}
              for s in range(6) for i in range(2)]
    monkeypatch.setattr(S.V, 'read_sample', lambda path: ({'sets': []}, sample))
    monkeypatch.setattr(S, 'set_dirs', lambda header: {'po': '/sets'})
    monkeypatch.setattr(S, 'student_policy', lambda spec, route, step: ('gibdo@d3first', None, __file__, 'sample'))
    calls = []

    def rewalk_visit(task, stop=None, slow=()):
        row = task[2]
        calls.append(row['seed'])
        if stop is not None and len(calls) == stop:
            raise S.Stopped('SIGTERM')
        if row['seed'] in slow:
            return {'key': S.visit_key(row), 'room': '5x65', 'status': 'over-budget', 'baseline': 500,
                    'seconds': 2.0}
        return {'key': S.visit_key(row), 'room': '5x65', 'status': 'fixed', 'frames': 450, 'baseline': 500,
                'seconds': 2.0}

    monkeypatch.setattr(S, 'rewalk_visit', lambda task: rewalk_visit(task, stop=2))
    args = SimpleNamespace(name='c1', work=str(tmp_path), student='T', jobs=1, limit=None, rooms=None,
                           estimate=False, retry=None, families=None, **S.DEFAULTS)
    assert S.rewalk(args) == 143                     # SIGTERM in the second visit: one kept
    monkeypatch.setattr(S, 'rewalk_visit', lambda task: rewalk_visit(task, slow=(2,)))
    calls.clear()
    no_queue.clear()
    assert S.rewalk(args) == 0
    assert calls == [2, 4]
    assert no_queue[0] == ('rewalk', 1, 3, 'visits') and no_queue[-1] == ('rewalk', 3, 3, 'visits')
    table = S.room_table(tmp_path / 'c1')[124]
    assert (table['wrong'], table['fixed'], table['dropped:over-budget']) == (3, 2, 1)
    # The drop again, with a bigger budget: only it is rewalked, and its new line stands.
    monkeypatch.setattr(S, 'rewalk_visit', rewalk_visit)
    calls.clear()
    retry = SimpleNamespace(**{**vars(args), 'retry': ['over-budget'], 'budget_frames': 600_000})
    assert S.rewalk(retry) == 0
    assert calls == [2]
    table = S.room_table(tmp_path / 'c1')[124]
    assert (table['wrong'], table['fixed'], table['baseline'] - table['frames']) == (3, 3, 150)
    assert [k['budget_frames'] for k in S.read_plan(tmp_path / 'c1')['rewalk']['knobs']][-1] == 600_000
    with pytest.raises(S.CorpusError):               # another student on the same name: refused
        S.rewalk(SimpleNamespace(**{**vars(args), 'student': 'U'}))


def test_rooms_are_read_in_the_index_s_labels():
    assert S.parse_rooms(['5x65,ox2c', '0x77c', '5:0x26']) == {'5x65', '0x2c', '0x77c', '5x26'}
    assert S.parse_rooms(None) is None


# ------------------------------------------------------------------------------------------------ finish

def rows(n: int, value: int) -> dict:
    return {'actions': np.full((n, 3), value, np.int64), 'mask': np.ones((n, 143), bool),
            'obs/x': np.full((n, 2), value, np.float32)}


def finish_case(tmp_path):
    """A work folder: 2 games, each a visit of steps 124 (5x65 E) and 123 (5x66 S); po/0's 5x65 visit had a wrong
    swing and was fixed; the base's files as the converter would have written them from the same visits."""
    from triforce.demos import write_demos
    folder = tmp_path / 'c1'
    (folder / S.SCAN_ROWS).mkdir(parents=True)
    sample = tmp_path / 'sample.jsonl'
    sample.write_text('\n'.join(json.dumps(x) for x in [{'kind': 'visit-sample', 'sets': []},
                      *({'set': 'po', 'seed': s, 'index': i, 'step': 124 - i} for s in (0, 1) for i in (0, 1))]))
    S.write_plan(folder, {'kind': S.KIND, 'name': 'c1', 'route': 'd3first', 'sample': str(sample),
                          'sample_sha1': S.sha1_file(sample), 'swing_check': S.swing_check_version()})
    scanned = {(s, i): rows(3 + i + s, 10 * s + i) for s in (0, 1) for i in (0, 1)}
    for s in (0, 1):
        name = S.rows_name(f'po/{s}/0')
        S.write_npz(folder / S.SCAN_ROWS / name, {f'{i}/{k}': v for i in (0, 1) for k, v in scanned[(s, i)].items()})
        S.Ledger(folder / S.SCAN_LEDGER).append({
            'key': f'po/{s}', 'set': 'po', 'seed': s, 'replay': f'{s}.tfreplay', 'replay_sha1': 'x', 'rows_file': name,
            'visits': [{'step': 124 - i, 'index': i, 'room': ['5x65', '5x66'][i], 'door': ['5_65e', '5_66s'][i],
                        'family': 'gibdo', 'frame_in': 100 * i, 'status': 'ok', 'baseline': 500, 'swings': 1,
                        'chances': 1, 'wrong': [{'k': 1}] if (s, i) == (0, 0) else []} for i in (0, 1)]})
    fixed = rows(4, 99)
    S.write_npz(folder / S.REWALK_ROWS / S.rows_name('po/0/0'), fixed)
    S.Ledger(folder / S.REWALK_LEDGER).append({'key': 'po/0/0', 'status': 'fixed', 'frames': 450, 'baseline': 500,
                                               'room': '5x65', 'seconds': 1.0})
    base = tmp_path / 'base'
    for i, door in ((0, '5_65e'), (1, '5_66s')):
        write_demos(base / f'mined-{door}.npz', S.concat([scanned[(0, i)], scanned[(1, i)]]))
    (base / 'mined-0_77c.npz').write_bytes(b'another step')
    args = SimpleNamespace(name='c1', work=str(tmp_path), base=str(base), install=False, allow_pending=False,
                           min_fixed=0.5, force=False)
    return folder, base, scanned, fixed, args


def test_finish_replaces_the_fixed_steps_file_and_keeps_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(S.jobs, 'require_job', lambda: None)
    folder, base, scanned, fixed, args = finish_case(tmp_path)
    assert S.finish(args) == 0
    out = folder / S.CORPUS
    with np.load(out / 'mined-5_65e.npz') as data:   # po/0's fixed rows, then po/1's right ones
        assert np.array_equal(data['actions'], np.concatenate([fixed['actions'], scanned[(1, 0)]['actions']]))
    assert (out / 'mined-5_66s.npz').read_bytes() == (base / 'mined-5_66s.npz').read_bytes()
    assert (out / 'mined-0_77c.npz').read_bytes() == b'another step'
    manifest = json.loads((out / S.MANIFEST).read_text())
    assert (manifest['fixed'], manifest['hits'], manifest['base']['parity']) == (1, 0, {'checked': 2, 'differ': []})
    assert manifest['replaced']['124'] == {'file': 'mined-5_65e.npz', 'rows': 8, 'visits': 2, 'fixed': 1}


def test_finish_refuses_a_base_its_scan_does_not_match(tmp_path, monkeypatch):
    from triforce.demos import write_demos
    monkeypatch.setattr(S.jobs, 'require_job', lambda: None)
    _, base, scanned, _, args = finish_case(tmp_path)
    write_demos(base / 'mined-5_66s.npz', scanned[(0, 1)])        # one visit short: the converter dropped one
    with pytest.raises(S.CorpusError, match='differ from the base'):
        S.finish(args)
    assert S.finish(SimpleNamespace(**{**vars(args), 'force': True})) == 0


def test_finish_copies_a_read_only_snapshot_and_runs_again(tmp_path, monkeypatch):
    """An installed snapshot's files are read-only: the copy is made writable, and a second finish replaces the
    first's corpus."""
    from triforce import store
    monkeypatch.setattr(S.jobs, 'require_job', lambda: None)
    folder, base, _, _, args = finish_case(tmp_path)
    store.make_readonly(base)
    try:
        assert S.finish(args) == 0
        assert S.finish(args) == 0
        assert (folder / S.CORPUS / S.MANIFEST).is_file()
    finally:
        store.make_writable(base)


def test_a_visit_that_raises_costs_only_itself(tmp_path, monkeypatch):
    """One visit of a game raises: it is `exception` (scanned again next run), the game's other visit keeps its rows."""
    monkeypatch.setattr(S.V, 'game_replay', lambda set_dir, replay: ({}, None))
    monkeypatch.setattr(S, 'sha1_file', lambda path: 'x')

    def scan_visit(row, route, replay, game, links):
        if row['index'] == 1:
            raise ValueError('a drifted machine')
        return {'step': row['step'], 'index': row['index'], 'status': 'ok', 'wrong': []}, rows(3, 7)

    monkeypatch.setattr(S, 'scan_visit', scan_visit)
    line = S.scan_game(('d3first', '/sets', games(1)[0][2], str(tmp_path)))
    assert [v['status'] for v in line['visits']] == ['ok', S.EXCEPTION]
    assert 'a drifted machine' in line['visits'][1]['detail']
    assert S.scanned_visits([line]) == {'po/0/0'}
    with np.load(tmp_path / line['rows_file']) as data:
        assert sorted(data.files) == ['0/actions', '0/mask', '0/obs/x']


def test_a_finisher_is_verified_by_its_replay(tmp_path):
    """The fixture's recorded visit, as a finisher: it qualifies and its replayed rows are the scan's; with another
    frame count, or an observation the replay doesn't see, it fails."""
    from triforce import visit_index as V
    case, replay = fixture('plain-wrong')
    played = V.play_recorded(case['row'], 'd3first', replay, None, tmp_path, check_ram=False)
    rows_ = list(zip(played.observations, played.actions))
    failure, arrays = S.verify(case['row'], 'd3first', replay, None, tmp_path, rows_, played.frames)
    assert failure is None
    assert np.array_equal(arrays['actions'], np.asarray(played.actions))
    failure, _ = S.verify(case['row'], 'd3first', replay, None, tmp_path, rows_, played.frames - 1)
    assert failure['reason'] == 'differs'
    seen = {**rows_[3][0], 'action_mask': ~np.asarray(rows_[3][0]['action_mask'])}
    failure, _ = S.verify(case['row'], 'd3first', replay, None, tmp_path, [*rows_[:3], (seen, rows_[3][1]),
                                                                            *rows_[4:]], played.frames)
    assert failure['reason'] == 'rows-differ'


def test_load_undoes_real_steps_exactly(tmp_path):
    """save, a detour of real steps, load, then the recorded step: the same observation, reward and info as the
    recorded step played straight (the aimless tracker and the rest restored with the episode)."""
    from triforce import visit_index as V
    from triforce.demos import action_indices, legal
    from triforce.model import MASK_KEY
    case, replay = fixture('plain-wrong')
    k = 5
    recorded = V.action_text(replay['table'], replay['actions'][k])
    straight = V.play_recorded(case['row'], 'd3first', replay, None, tmp_path, check_ram=False, stop=k)
    obs_a, reward_a, *_, info_a = straight.env.step(recorded)
    played = V.play_recorded(case['row'], 'd3first', replay, None, tmp_path, check_ram=False, stop=k)
    env, obs = played.env, played.obs
    state = env.save()
    for _ in range(3):                               # a detour of whatever walks the mask allows
        move = next(m for m in ('MOVE S 16', 'MOVE W 16', 'MOVE N 16', 'MOVE E 16')
                    if legal(obs[MASK_KEY], action_indices(m)))
        obs, _, terminated, truncated, _ = env.step(move)
        if terminated or truncated:                  # load undoes an ended episode too
            break
    env.load(state)
    obs_b, reward_b, *_, info_b = env.step(recorded)
    assert reward_a == reward_b and info_a['rewards'] == info_b['rewards']
    assert all(np.array_equal(obs_a[key], obs_b[key]) for key in obs_a)
    assert info_a['total_frames'] == info_b['total_frames']

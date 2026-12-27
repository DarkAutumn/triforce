"""`triforce.demo_rewrite` (docs/demo-rewrite.md): the swing judge and the bomb record on recorded visits of 2.0.4.0's
games (`tests/fixtures/demo_rewrite/`, `make_fixtures.py`), the aids at a decision, the rewalk's search on a scripted
env, both passes' ledgers, resume and progress, and the finish's recheck, files, parity and gates."""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from triforce import demo_rewrite as S

FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'demo_rewrite'


# ------------------------------------------------------------------------------------------------ recorded visits

def fixture(name: str):
    """A fixture visit: its sample row (its entry state beside it) and its replay as `play_recorded` reads it."""
    case = json.loads((FIXTURES / f'{name}.json').read_text())
    replay = {'timing': 'V1', **case['replay'], 'set_dir': FIXTURES, 'frames': np.asarray(case['replay']['frames']),
              'actions': np.asarray(case['replay']['actions'])}
    return case, replay


def scanned(name: str, tmp_path) -> dict:
    case, replay = fixture(name)
    record, rows = S.scan_visit(case['row'], 'd3first', replay, None, tmp_path, S.Aids(), check_ram=False)
    assert record['status'] == 'ok', record
    assert rows['actions'].shape[0] == case['row']['decisions']
    return record


def env_at(name: str, k: int, tmp_path):
    """The env at decision ``k`` of a fixture visit (its recorded actions played up to there)."""
    from triforce import visit_index as V
    case, replay = fixture(name)
    return V.play_recorded(case['row'], 'd3first', replay, None, tmp_path, check_ram=False, stop=k).env


def judged_at(name: str, k: int, action: str, tmp_path) -> dict:
    """``action`` judged at decision ``k`` of a fixture visit."""
    env = env_at(name, k, tmp_path)
    before = bytes(env.state.ram)
    judged = env.judge_swing(action)
    assert bytes(env.state.ram) == before, "judging a swing leaves the episode where it was"
    return judged


def defects(record: dict, kind: str) -> list:
    return [d for d in record['defects'] if d['kind'] == kind]


def test_a_known_wrong_plain_swing_is_found(tmp_path):
    """2.0.4.0 never split: a plain swing where a split hits two monsters (one each side), found where the fixture's
    maker found it, the right split named."""
    case, _ = fixture('plain-wrong')
    record = scanned('plain-wrong', tmp_path)
    first = defects(record, 'wrong-swing')[0]
    assert (first['k'], first['taken'], first['right']) == (case['wrong']['k'], case['wrong']['taken'],
                                                             case['wrong']['right'])
    assert first['right_hits'] > first['taken_hits'] and first['right_hits'] >= 2


def test_a_known_right_swing_is_not_flagged(tmp_path):
    """A visit whose swings are all right (one monster in reach at a time): no wrong swing, every swing judged."""
    record = scanned('all-right', tmp_path)
    assert not defects(record, 'wrong-swing')
    assert record['swings'] > 0


def test_a_one_sided_split_is_wrong_and_a_two_sided_one_right(tmp_path):
    """At the wrong plain swing's decision: the split that hits both sides is right; a split there that doesn't is
    wrong, and the two-sided one is named in its place."""
    case, _ = fixture('plain-wrong')
    w = case['wrong']
    assert not judged_at('plain-wrong', w['k'], w['right'], tmp_path)['wrong']
    j = judged_at('plain-wrong', w['k'], w['one_sided_split'], tmp_path)
    assert j['right'] == case['wrong']['one_sided_right'] and 'SPLIT' in j['right']


def test_a_split_with_one_monster_is_put_right_as_a_plain_swing(tmp_path):
    """A split where fewer than two monsters are there to hit: wrong, a plain swing of its kind the right one."""
    case, _ = fixture('all-right')
    s = case['single']
    kind, d = s['taken'].split()[:2]
    j = judged_at('all-right', s['k'], f'{kind} {d} SPLIT', tmp_path)
    assert j['wrong'] and j['right'] == s['split_right']
    assert j['right'].split()[0] == kind and 'SPLIT' not in j['right']


def test_beams(tmp_path):
    """With BEAMS offered (full hearts): the beam's predicted hit counts for the side it leaves toward, so a BEAMS
    split is two-sided where the plain swing hit one."""
    case, _ = fixture('beams')
    b = case['beams']
    taken = judged_at('beams', b['k'], b['taken'], tmp_path)
    assert taken['wrong'] and taken['right'] == case['beams']['split']


def test_a_missed_bomb_is_found_and_drawn_again_to_a_hit_or_another_action(tmp_path):
    """A bomb whose look-ahead credits nothing and whose blast hurt nothing: the scan names its BOMB; at that
    decision the bomb check fails it, and the aids mask it and take what the student draws next, a BOMB whose check
    passes or another kind."""
    case, _ = fixture('missed-bomb')
    m = case['missed']
    record = scanned('missed-bomb', tmp_path)
    assert any(d['k'] == m['k'] for d in defects(record, 'missed-bomb')), record['defects']
    env = env_at('missed-bomb', m['k'], tmp_path)
    before = bytes(env.state.ram)
    check = env.check_bomb(m['taken'])
    assert check is not None and not check['hits'] and bytes(env.state.ram) == before
    d = m['taken'].split()[1]
    order = [m['taken'], *(f'BOMB {o}' for o in 'NSWE' if o != d), 'MOVE N 16']
    aids = S.Aids()
    action, note = aids.decide(env, lambda masked: next(S.indices(t) for t in order
                                                       if S.joint(S.indices(t)) not in masked))
    assert note['masked'][0] == [m['taken'], 'bomb-misses']
    played = S.text_of(action)
    assert played != m['taken']
    assert not played.startswith('BOMB') or env.check_bomb(played)['hits'], note


def test_a_spoiling_swing_is_found_and_masked_with_its_sweep_untested(tmp_path):
    """A sword swing into a live bomb's target spoiled it: the scan names the swing; at that decision the spoil check
    fails it, and the aids mask it with the swings sweeping its way without checking them."""
    case, _ = fixture('spoiled-bomb')
    sp = case['spoiled']
    record = scanned('spoiled-bomb', tmp_path)
    assert any(d['k'] == sp['k'] for d in defects(record, 'spoiled-bomb')), record['defects']
    env = env_at('spoiled-bomb', sp['k'], tmp_path)
    assert env.bombs['live']
    check = env.check_spoil(sp['taken'])
    assert check['fails'] and check['why'] == 'spoiled'
    swept = S.sweep(sp['taken'])
    order = [*swept, 'MOVE N 16', 'MOVE S 16', 'MOVE W 16', 'MOVE E 16']
    counting = Counting(env)
    action, note = S.Aids().decide(counting, lambda masked: next((S.indices(t) for t in order
                                                                  if S.joint(S.indices(t)) not in masked), None))
    assert note['masked'][0][:2] == [sp['taken'], 'spoils-spoiled'] and note['masked'][0][2] == swept
    assert counting.spoils == [sp['taken']], "the sweep is masked untested"
    assert S.text_of(action).startswith('MOVE')


class Counting:
    """An env whose spoil checks are counted."""

    def __init__(self, env):
        self.env, self.spoils = env, []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def check_spoil(self, text):
        self.spoils.append(text)
        return self.env.check_spoil(text)


@pytest.mark.parametrize('name', ['wall-bomb', 'wall-exit'])
def test_a_bomb_that_opens_a_route_wall_is_a_hit(name, tmp_path):
    """A bomb at 1x53's or 9x56's route wall (a wall-fight room) that opened it is no missed bomb, whatever it
    caught; the bomb check calls it a route wall's. So is one whose hole Link walks through in the step it opens
    (4x21, 9x06: the record sees the opening from the room he leaves by)."""
    from triforce import visit_index as V
    case, replay = fixture(name)
    w = case['wall']
    record = scanned(name, tmp_path)
    assert not any(d['k'] == w['k'] for d in defects(record, 'missed-bomb')), record['defects']
    check = env_at(name, w['k'], tmp_path).check_bomb(w['taken'])
    assert check['hits'] and check['route_wall']
    ended = V.play_recorded(case['row'], 'd3first', replay, None, tmp_path, check_ram=False).env.bombs['ended']
    bomb = next(b for b in ended if b['laid'] == w['k'])
    assert bomb['wall'] and not bomb['missed'] and bomb['cut_short'] == (name == 'wall-exit'), bomb


def test_a_bomb_the_dodongo_was_stunned_by_or_swallowed_is_a_hit(tmp_path):
    """2x0e: a bomb whose blast hurt nothing but the Dodongo swallowed it or its blast or clouds stunned him (the
    game tests slot $10's bomb in states $12-$14 against a walking Dodongo, asm:Dodongo_CheckBombHit): no missed bomb
    (FableDemoImpl P1: the record had read the clouds' stun and the eat across a step as misses)."""
    from triforce import visit_index as V
    case, replay = fixture('dodongo-bomb')
    k = case['dodongo']['k']
    record = scanned('dodongo-bomb', tmp_path)
    assert not any(d['k'] == k for d in defects(record, 'missed-bomb')), record['defects']
    ended = V.play_recorded(case['row'], 'd3first', replay, None, tmp_path, check_ram=False).env.bombs['ended']
    bomb = next(b for b in ended if b['laid'] == k)
    assert bomb['dodongo'] and not bomb['hurt'] and not bomb['missed'], bomb
    env = env_at('dodongo-bomb', k, tmp_path)
    before = bytes(env.state.ram)
    check = env.check_bomb(case['dodongo']['taken'])     # None: swallowed within its BOMB step, no bomb laid to miss
    assert check is None or check['hits'], check
    assert bytes(env.state.ram) == before


def test_a_bomb_the_dodongo_walks_away_from_fails_the_bomb_check(tmp_path):
    """2x0e: nothing credits a Dodongo's swallow or stun ahead, so the check plays the bomb to its end with no input
    after it; one he never takes fails it (the smoke's 1001/99 had passed on the room alone, 1,652 branches
    discarded after)."""
    case, _ = fixture('dodongo-miss')
    m = case['missed']
    record = scanned('dodongo-miss', tmp_path)
    assert any(d['k'] == m['k'] and not d['predicted'] for d in defects(record, 'missed-bomb')), record['defects']
    env = env_at('dodongo-miss', m['k'], tmp_path)
    before = bytes(env.state.ram)
    check = env.check_bomb(m['taken'])
    assert check['dodongo'] and not check['hits'], check
    assert bytes(env.state.ram) == before


def test_the_recheck_replays_rows_and_finds_the_defects(tmp_path):
    """`replay_rows` (verify's and finish's): a clean visit's own rows pass; the bomb fixtures' recorded rows fail on
    their defects (4x32's visit spoils a bomb before it misses one; 4x31's spoils one)."""
    from triforce import visit_index as V
    for name, want in (('all-right', None), ('missed-bomb', 'bomb-spoiled'), ('spoiled-bomb', 'bomb-spoiled')):
        case, replay = fixture(name)
        played = V.play_recorded(case['row'], 'd3first', replay, None, tmp_path, check_ram=False)
        failure, arrays = S.replay_rows(case['row'], 'd3first', replay, None, tmp_path, played.actions, played.frames,
                                        S.Aids())
        if want is None:
            assert failure is None and np.array_equal(arrays['actions'], np.asarray(played.actions))
        else:
            assert failure is not None and failure['criterion'] == 'defects', failure
            assert failure['reason'] in (want, 'wrong-swing'), failure
    # The record itself names both kinds on 4x32's visit.
    case, replay = fixture('missed-bomb')
    ended = V.play_recorded(case['row'], 'd3first', replay, None, tmp_path, check_ram=False).env.bombs['ended']
    assert any(b['missed'] and b['laid'] == case['missed']['k'] for b in ended), ended


def test_a_finisher_is_verified_by_its_replay(tmp_path):
    """The fixture's recorded visit, as a finisher (its wrong swing put right where the scan found it, the rest as
    recorded): it qualifies and its replayed rows are the search's; with another frame count, or an observation the
    replay doesn't see, it fails; the recorded rows themselves fail on their wrong swing."""
    from triforce import visit_index as V
    case, replay = fixture('all-right')
    played = V.play_recorded(case['row'], 'd3first', replay, None, tmp_path, check_ram=False)
    rows_ = list(zip(played.observations, played.actions))
    failure, arrays = S.verify(case['row'], 'd3first', replay, None, tmp_path, rows_, played.frames, S.Aids())
    assert failure is None
    assert np.array_equal(arrays['actions'], np.asarray(played.actions))
    failure, _ = S.verify(case['row'], 'd3first', replay, None, tmp_path, rows_, played.frames - 1, S.Aids())
    assert failure['reason'] == 'differs'
    seen = {**rows_[3][0], 'action_mask': ~np.asarray(rows_[3][0]['action_mask'])}
    failure, _ = S.verify(case['row'], 'd3first', replay, None, tmp_path, [*rows_[:3], (seen, rows_[3][1]),
                                                                            *rows_[4:]], played.frames, S.Aids())
    assert failure['reason'] == 'rows-differ'
    case, replay = fixture('plain-wrong')
    played = V.play_recorded(case['row'], 'd3first', replay, None, tmp_path, check_ram=False)
    failure, _ = S.verify(case['row'], 'd3first', replay, None, tmp_path, list(zip(played.observations,
                                                                                  played.actions)),
                          played.frames, S.Aids())
    assert failure['reason'] == 'wrong-swing'


def test_load_undoes_real_steps_exactly(tmp_path):
    """save, a detour of real steps, load, then the recorded step: the same observation, reward and info as the
    recorded step played straight (the aimless tracker, the bomb record and the rest restored with the episode)."""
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


def test_the_scan_drops_a_visit_that_leaves_the_recording(tmp_path):
    """The scan's play is the converter's, RAM check on: a visit `visit_index demos` drops as diverged is no rewrite
    candidate (the smoke's `1003/187`: 0x2f's take-any cave, step 187). The visit_index fixture from its own entry
    state scans clean; from a machine the chain never had (its random register written, `_diverging`) it is dropped
    at decision 0, with no rows, though without the check it plays through."""
    import shutil
    from triforce import _native, visit_index as V
    vfix = FIXTURES.parent / 'visit_index'
    row = json.loads((vfix / 'mined-take-any.json').read_text())
    assert row['step'] == 187
    replay, game = V.game_replay(vfix, row['replay'])
    (links := tmp_path / 'links').mkdir()
    record, rows = S.scan_visit(row, 'd3first', replay, game, links, S.Aids())
    assert record['status'] == 'ok' and rows['actions'].shape[0] == row['decisions']

    shutil.copy(vfix / row['replay'], tmp_path)
    state = (vfix / 'mined-take-any.state').read_bytes()
    machine = _native.Game()
    machine.load(state, randomize_rng=False, controllable=True)
    poked = _native.state_poke(state, [(0x18, machine.read(0x18) ^ 0xFF)])
    (tmp_path / 'mined-take-any.state').write_bytes(bytes(poked))
    replay, game = V.game_replay(tmp_path, row['replay'])
    (links := tmp_path / 'links2').mkdir()
    record, rows = S.scan_visit(row, 'd3first', replay, game, links, S.Aids())
    assert record['status'] == 'diverged' and rows is None and record['detail'].startswith('decision 0 (frame 25)')
    assert not record['defects']
    (links := tmp_path / 'links3').mkdir()
    unchecked, _ = S.scan_visit(row, 'd3first', replay, game, links, S.Aids(), check_ram=False)
    assert unchecked['status'] == 'ok'


def test_a_step_rewalked_whole_keeps_the_visit_that_leaves_the_recording(tmp_path):
    """`scan --rewalk-left STEP` (9x42 under r45-int's new opening macro): the visit that leaves the recording is kept
    with no rows and one defect at decision 0, `left-recording`, so the rewalk plays it whole from its entry state; its
    baseline is the recording's, as the clean scan reads it."""
    import shutil
    from triforce import _native, visit_index as V
    vfix = FIXTURES.parent / 'visit_index'
    row = json.loads((vfix / 'mined-take-any.json').read_text())
    replay, game = V.game_replay(vfix, row['replay'])
    (links := tmp_path / 'links').mkdir()
    clean, _ = S.scan_visit(row, 'd3first', replay, game, links, S.Aids(), rewalk_left=True)
    assert clean['status'] == 'ok' and not clean['defects']        # a visit that stays on the recording: as before
    shutil.copy(vfix / row['replay'], tmp_path)
    state = (vfix / 'mined-take-any.state').read_bytes()
    machine = _native.Game()
    machine.load(state, randomize_rng=False, controllable=True)
    poked = _native.state_poke(state, [(0x18, machine.read(0x18) ^ 0xFF)])
    (tmp_path / 'mined-take-any.state').write_bytes(bytes(poked))
    replay, game = V.game_replay(tmp_path, row['replay'])
    (links := tmp_path / 'links2').mkdir()
    record, rows = S.scan_visit(row, 'd3first', replay, game, links, S.Aids(), rewalk_left=True)
    assert record['status'] == 'ok' and rows is None and S.left_recording(record)
    assert [(d['k'], d['kind'], d['reason']) for d in record['defects']] == [(0, S.LEFT, 'diverged')]
    assert record['baseline'] == clean['baseline'] and record['swings'] == record['bombs'] == 0


def test_the_scan_s_ram_check_holds_through_judged_swings_and_bombs(tmp_path):
    """The swing judge and the bomb checks run between the RAM checks of two decisions: they leave the machine as they
    found it, so 4x32's Bubble visit (10 swings, 2 BOMBs) scans clean with the check on."""
    from triforce import visit_index as V
    vfix = FIXTURES.parent / 'visit_index'
    row = json.loads((vfix / 'mined-bubble.json').read_text())
    replay, game = V.game_replay(vfix, row['replay'])
    record, rows = S.scan_visit(row, 'd3first', replay, game, tmp_path, S.Aids())
    assert record['status'] == 'ok', record
    assert record['swings'] == 10 and record['judged'] >= 10 and record['bombs'] >= 1
    assert rows['actions'].shape[0] == row['decisions']


def test_a_work_folder_scanned_without_the_ram_check_is_refused():
    plan = {'name': 'old', 'swing_check': S.swing_check_version(), 'criteria_version': S.V.CRITERIA_VERSION}
    with pytest.raises(S.CorpusError, match='RAM check'):
        S.check_version(plan)


# ------------------------------------------------------------------------------------------------ the aids

class FakeEnv:
    """An env for the aids alone: the BOMBs of ``misses`` hit nothing, the swings of ``spoilers`` spoil the live bomb
    (``live``), and ``judge(text, exclude)`` judges a swing (default: right). Every check is counted."""

    def __init__(self, live=False, misses=(), spoilers=(), judge=None):
        self.live, self.misses, self.spoilers, self.judge = live, set(misses), set(spoilers), judge
        self.calls: Counter = Counter()
        self.judged: list = []

    @property
    def state(self):
        return SimpleNamespace(ram=b'one machine')

    @property
    def bombs(self):
        return {'live': self.live, 'ended': [], 'pending': []}

    def check_bomb(self, text):
        self.calls[('bomb', text)] += 1
        return {'hits': text not in self.misses, 'frames': 50}

    def check_spoil(self, text):
        self.calls[('spoil', text)] += 1
        if not self.live:
            return None
        fails = text in self.spoilers
        return {'fails': fails, 'why': 'spoiled' if fails else '', 'frames': 60}

    def judge_swing(self, text, exclude=None):
        self.judged.append((text, list(exclude or [])))
        if self.judge is not None:
            return self.judge(text, list(exclude or []))
        return {'wrong': False, 'right': None, 'why': 'plain-best', 'taken': {'frames': 13}, 'tries': []}


def student(probs: dict) -> np.ndarray:
    """Joint log-probs with ``probs`` (text: probability) and nothing else."""
    lp = np.full(352, -np.inf, dtype=np.float32)
    for text, p in probs.items():
        lp[S.joint(S.indices(text))] = np.log(p)
    return lp


def greedy(env, probs: dict):
    """The aids' decision with the student's argmax drawn each time (`Search.choose`)."""
    search = S.Search(env, None, 'sample', 0, KNOBS, 1, lambda node: None)
    lp = student(probs)
    return S.Aids().decide(env, lambda masked: search.choose(lp, True, masked))


def test_a_missed_bomb_is_masked_and_the_student_draws_again():
    env = FakeEnv(misses={'BOMB N'})
    action, note = greedy(env, {'BOMB N': 0.5, 'BOMB S': 0.3, 'MOVE N 16': 0.2})
    assert S.text_of(action) == 'BOMB S' and note['masked'] == [['BOMB N', 'bomb-misses']]
    # Every BOMB misses: the student's next choice, another kind.
    env = FakeEnv(misses={'BOMB N', 'BOMB S'})
    action, note = greedy(env, {'BOMB N': 0.5, 'BOMB S': 0.3, 'MOVE N 16': 0.2})
    assert S.text_of(action) == 'MOVE N 16' and len(note['masked']) == 2
    # No bomb live: no swing is spoil-checked.
    env = FakeEnv()
    action, _ = greedy(env, {'SWORD E': 1.0})
    assert S.text_of(action) == 'SWORD E' and not any(k == 'spoil' for k, _ in env.calls)


def test_a_spoiling_swing_is_masked_with_its_sweep_and_the_sweep_is_not_tested():
    """SWORD E spoils: SWORD E, its splits through E (E SPLIT, W SPLIT) and the BEAMS ones are masked without a check;
    the student's next choice that passes is played."""
    assert S.sweep('SWORD E') == ['SWORD E', 'SWORD E SPLIT', 'SWORD W SPLIT', 'BEAMS E', 'BEAMS E SPLIT',
                                  'BEAMS W SPLIT']
    assert S.sweep('BEAMS N') == ['BEAMS N', 'BEAMS N SPLIT', 'BEAMS S SPLIT']
    assert S.sweep('SWORD E SPLIT') == ['SWORD E SPLIT'] and S.sweep('ARROW E') == ['ARROW E']
    env = FakeEnv(live=True, spoilers={'SWORD E'})
    action, note = greedy(env, {'SWORD E': 0.4, 'SWORD W SPLIT': 0.3, 'BEAMS E': 0.1, 'MOVE N 16': 0.2})
    assert S.text_of(action) == 'MOVE N 16'
    assert [k for k in env.calls if k[0] == 'spoil'] == [('spoil', 'SWORD E')]
    # BEAMS E spoiling (perhaps by its beam alone) leaves SWORD E to be checked when drawn.
    env = FakeEnv(live=True, spoilers={'BEAMS E'})
    action, _ = greedy(env, {'BEAMS E': 0.5, 'SWORD E': 0.3, 'MOVE N 16': 0.2})
    assert S.text_of(action) == 'SWORD E'


def test_every_attack_direction_masked_still_leaves_a_move():
    """All four swings spoil: each is masked in turn (the splits with them, untested) and the student moves."""
    env = FakeEnv(live=True, spoilers={f'SWORD {d}' for d in 'NSWE'})
    action, note = greedy(env, {'SWORD N': 0.3, 'SWORD S': 0.25, 'SWORD W': 0.2, 'SWORD E': 0.15,
                                'SWORD N SPLIT': 0.05, 'MOVE N 16': 0.05})
    assert S.text_of(action) == 'MOVE N 16'
    assert note['drawn'] == ['SWORD N', 'SWORD S', 'SWORD W', 'SWORD E', 'MOVE N 16']
    assert sum(1 for k in env.calls if k[0] == 'spoil') == 4


def test_a_right_swing_that_would_spoil_is_excluded_and_judged_again():
    """The judge names SWORD E SPLIT right for SWORD E; it spoils the live bomb: it is excluded, SWORD E judged again
    (right), and played. With no bomb live it is put right."""
    def judge(text, exclude):
        if 'SWORD E SPLIT' in exclude:
            return {'wrong': False, 'right': None, 'why': 'plain-best', 'taken': {'frames': 13}, 'tries': []}
        return {'wrong': True, 'right': 'SWORD E SPLIT', 'why': 'plain-where-split-hits-two',
                'taken': {'frames': 13}, 'tries': [{'frames': 13}]}
    env = FakeEnv(live=True, spoilers={'SWORD E SPLIT'}, judge=judge)
    action, note = greedy(env, {'SWORD E': 1.0})
    assert S.text_of(action) == 'SWORD E' and 'put_right' not in note
    assert env.judged == [('SWORD E', []), ('SWORD E', ['SWORD E SPLIT'])]
    env = FakeEnv(live=False, judge=judge)
    action, note = greedy(env, {'SWORD E': 1.0})
    assert S.text_of(action) == 'SWORD E SPLIT' and note['put_right'] == ['SWORD E', 'SWORD E SPLIT']


def test_nothing_left_ends_the_branch_stuck():
    action, note = greedy(FakeEnv(misses={'BOMB N'}), {'BOMB N': 1.0})
    assert action is None and note['stuck']


# ------------------------------------------------------------------------------------------------ the search

FAST, SLOW, HURT, SWING, BOMB, TAKE = (S.indices(t) for t in ('MOVE N 16', 'MOVE S 16', 'MOVE W 16', 'SWORD N',
                                                              'BOMB N', 'MOVE E 16'))


class Scripted:
    """An env of three corridor steps: FAST (10 frames) and SLOW (30) go on, HURT costs half a heart, SWING (SWORD N)
    is judged wrong and MOVE N 16 is right, BOMB lays a bomb that ends missed on the next step (the bomb check passes
    it: only the record catches it); the third step on ends the visit."""

    def __init__(self, bomb_ends=None):
        self.s = {'frames': 0, 'health': 3.0, 'done': 0, 'bombs': [], 'live': False}
        self.bomb_ends = bomb_ends or {'missed': True, 'spoiled_by_swing': False}

    def save(self):
        return json.loads(json.dumps(self.s))

    def load(self, state):
        self.s = json.loads(json.dumps(state))

    @property
    def state(self):
        return SimpleNamespace(ram=json.dumps(self.s, sort_keys=True).encode(),
                               room={'item_taken': self.s.get('taken', False)})

    @property
    def bombs(self):
        return {'live': self.s['live'], 'ended': list(self.s['bombs']), 'pending': []}

    def judge_swing(self, action, exclude=None):
        return {'wrong': True, 'right': 'MOVE N 16', 'why': 'x', 'taken': {'frames': 13}, 'tries': [{'frames': 13}]}

    def check_bomb(self, text):
        return {'hits': True, 'frames': 5}

    def check_spoil(self, text):
        return None

    def step(self, action):
        action = tuple(action)
        if self.s['live']:
            self.s['bombs'].append({'laid': self.s['done'] - 1, **self.bomb_ends})
            self.s['live'] = False
        if action == HURT:
            self.s['health'] -= 0.5
        if action == BOMB:
            self.s['live'] = True
        if action == TAKE:                           # walks over the room's treasure
            self.s['taken'] = True
        self.s['frames'] += 30 if action == SLOW else 10
        self.s['done'] += 1
        ended = self.s['done'] >= 3
        info = {'total_frames': self.s['frames'], 'health': self.s['health'],
                'outcome': 'success' if ended else None, 'ending': 'exit' if ended else None}
        return obs(self.s['done']), 1.0 - S.joint(action) / 1000, ended, False, info


def obs(n: int) -> dict:
    return {'o': n, 'action_mask': np.ones(143, bool)}


class Leaning:
    """A student whose most likely action is SLOW, with FAST and HURT close behind (`choose` samples them)."""
    probs = {'MOVE S 16': 0.5, 'MOVE N 16': 0.25, 'MOVE W 16': 0.25}

    def joint_log_probs(self, obs):
        return student(self.probs)[None], np.zeros(1)


class Hurting(Leaning):
    probs = {'MOVE W 16': 1.0}


class Swinging(Leaning):
    probs = {'SWORD N': 1.0}


class Bombing(Leaning):
    probs = {'BOMB N': 0.5, 'MOVE N 16': 0.5}


class Taking(Leaning):
    probs = {'MOVE E 16': 0.5, 'MOVE N 16': 0.5}


KNOBS = {'branches': 8, 'keep': 3, 'restarts': 2, 'finishers': 40, 'budget_frames': 20_000, 'wall': 30.0,
         'segment_frames': 480, 'act': 'sample', 'unqualified_stop': 8}


def search(policy, baseline=90, verify=lambda node: None, script=None, env=None, refuses=False, **knobs):
    env = env or Scripted()
    root = S.Node(env.save(), obs(0), 3.0, 0, 0.0, [], None)
    knobs = {**KNOBS, **knobs}
    search_ = S.Search(env, policy, knobs['act'], baseline, knobs, 1, verify, refuses=refuses, trace=True)
    return search_.run(root, script)


def test_the_search_keeps_its_median_finisher_and_discards_hit_branches():
    finishers, tally = search(Leaning())
    assert finishers, tally
    assert finishers[0].frames == 30                 # fast three times: the student's greedy line is 90
    assert len(finishers) == 40 and [f.frames for f in finishers] == sorted(f.frames for f in finishers)
    # The luckiest line of 40 is not the one a demonstration shows (2.1.0.0): the median is.
    assert S.typical(finishers) is finishers[19] and S.typical(finishers).frames > 30
    assert S.typical(finishers[:1]) is finishers[0]
    assert tally['hit'] > 0
    for f in finishers:                              # no finisher went through a hurt step
        assert all(a != HURT for _, a in f.all_rows())


def test_a_finisher_counts_even_over_the_original():
    """The owner, Dec 17: the rewritten visit MAY be slower than the original; no branch is cut against the
    original's frames (25 here, under the best line's 30), only against the best finisher so far."""
    finishers, tally = search(Leaning(), baseline=25)
    assert finishers and finishers[0].frames == 30
    assert all(f.frames >= 30 for f in finishers) and tally['hopeless'] == 0


def test_a_finisher_that_fails_the_criteria_never_counts():
    """Every line under 70 frames leaves a drop (say): a valid 70 is still found, the faster ones not kept."""
    def verify(node):
        return None if node.frames >= 70 else {'reason': 'heal-drop'}
    finishers, tally = search(Leaning(), verify=verify)
    assert finishers and finishers[0].frames == 70
    assert tally['unqualified'] > 0 and tally['unqualified:heal-drop'] == tally['unqualified']


def test_a_visit_whose_finishers_all_fail_stops_at_the_unqualified_stop():
    """Every finisher leaves a drop: the search gives up after `unqualified_stop` of them (a retry round raises it),
    not before, and well inside its budget."""
    def verify(node):
        return {'reason': 'bomb-drop'}
    for stop in (3, 12):
        finishers, tally = search(Leaning(), verify=verify, unqualified_stop=stop, budget_frames=200_000)
        assert not finishers and tally['given_up'] == 1 and tally['over_budget'] == 0
        assert stop <= tally['unqualified'] < stop + KNOBS['branches']


def test_a_segment_all_of_whose_branches_are_hit_is_tried_again_up_to_the_cap():
    finishers, tally = search(Hurting(), budget_frames=20_000)
    assert finishers == []
    assert tally['restarts'] == KNOBS['restarts']
    assert tally['hit'] == tally['branches'] and tally['finish'] == 0
    assert tally['hopeless'] == 1 and tally['over_budget'] == 0


def test_a_wrong_swing_of_the_student_is_put_right_and_ends_the_segment():
    finishers, tally = search(Swinging())
    assert finishers and finishers[0].frames == 30
    rows = finishers[0].all_rows()
    assert [a for _, a in rows] == [FAST] * 3        # MOVE N 16 played and recorded instead of the swing
    assert finishers[0].overridden == 3
    assert tally['survive'] > 0                      # each swing closed a segment
    assert tally['aid:judge-remembered'] > 0         # later passes meet the same states: judged once
    assert S.corrections(finishers[0].all_notes()) == {'swing-put-right': 3}


def test_a_branch_whose_bomb_misses_or_spoils_is_discarded():
    """The bomb check passed it, the record says it hit nothing (or a swing spoiled it): the branch is discarded,
    and every finisher is a line without that bomb."""
    for ends, how in (({'missed': True, 'spoiled_by_swing': False}, 'bomb-missed'),
                      ({'missed': False, 'spoiled_by_swing': True}, 'bomb-spoiled')):
        finishers, tally = search(Bombing(), env=Scripted(ends))
        assert tally[how] > 0, tally
        # (one laid on the last step has no end here; `verify` judges those)
        assert finishers and all(a != BOMB for f in finishers for _, a in f.all_rows()[:-1])


def test_a_branch_that_takes_a_refused_treasure_is_discarded():
    """A step that refuses its room's treasure (5x65 heading W): the branch is discarded the step the item-taken flag
    rises, and every finisher left it (the same search on a step that takes it keeps the faster lines through it)."""
    finishers, tally = search(Taking(), refuses=True)
    assert tally['refused-taken'] > 0 and finishers
    assert all(a != TAKE for f in finishers for _, a in f.all_rows())
    finishers, tally = search(Taking())
    assert tally['refused-taken'] == 0


def test_the_recorded_tail_is_one_branch_to_the_exit():
    finishers, tally = search(Hurting(), script=[FAST] * 3, budget_frames=1_000)
    assert tally['tail:finish'] == 1
    assert finishers and finishers[0].frames == 30


class Slow(Scripted):
    """Each step takes 50 ms of wall clock (a loaded machine)."""

    def step(self, action):
        import time
        time.sleep(0.05)
        return super().step(action)


def test_the_wall_stops_a_branch_between_decisions():
    """Issue 3 of the smoke (a visit 468 s past its 240 s wall): the wall is tested before every decision, not only
    between branches, so a branch to the exit (here the recorded tail, 3 steps of 50 ms under an 80 ms wall) stops
    mid-way, ``out-of-time``, and no branch starts after it."""
    finishers, tally = search(Hurting(), script=[FAST] * 3, env=Slow(), wall=0.08)
    assert finishers == [] and tally['tail:out-of-time'] == 1 and tally['branches'] == 0
    assert tally['over_wall'] == 1 and tally['over_budget'] == 1


def test_the_wall_counts_from_the_visit_s_start():
    """``started``: the student's load and the prefix spend the wall too; a search started with it spent plays
    nothing."""
    import time
    env = Scripted()
    s = S.Search(env, Leaning(), 'sample', 90, KNOBS, 1, lambda node: None, started=time.monotonic() - KNOBS['wall'])
    finishers, tally = s.run(S.Node(env.save(), obs(0), 3.0, 0, 0.0, [], None), [FAST] * 3)
    assert finishers == [] and tally['tail:out-of-time'] == 1 and env.s['done'] == 0 and tally['over_wall'] == 1


def test_a_segment_the_wall_cuts_is_no_restart():
    """The wall stops a frontier branch mid-way (``out-of-time`` in the trace) and the round with it: nothing is drawn
    again, so no restart is counted or traced."""
    s = S.Search(Slow(), Leaning(), 'sample', 90, {**KNOBS, 'wall': 0.08}, 1, lambda node: None, trace=True)
    finishers, tally = s.run(S.Node(Scripted().save(), obs(0), 3.0, 0, 0.0, [], None))
    assert finishers == [] and tally['out-of-time'] == 1 and tally['restarts'] == 0
    assert [t['how'] for t in s.trace] == ['out-of-time']


def test_the_trace_names_every_branch_s_end():
    s = S.Search(Scripted(), Leaning(), 'sample', 90, KNOBS, 1, lambda node: None, trace=True)
    finishers, tally = s.run(S.Node(Scripted().save(), obs(0), 3.0, 0, 0.0, [], None))
    ends = Counter(t['how'] for t in s.trace)
    assert ends['finish'] == tally['finish'] and ends['hit'] == tally['hit']
    assert sum(t['verified'] for t in s.trace) == len(finishers)
    s = S.Search(Scripted(), Hurting(), 'sample', 90, KNOBS, 1, lambda node: None, trace=True)
    _, tally = s.run(S.Node(Scripted().save(), obs(0), 3.0, 0, 0.0, [], None))
    restarts = [t for t in s.trace if t['how'] == 'restart']
    assert len(restarts) == tally['restarts'] > 0 and all(t['detail'] == {'hit': 8} for t in restarts)
    s = S.Search(Scripted(), Leaning(), 'sample', 90, KNOBS, 1, lambda node: {'reason': 'heal-drop'}, trace=True)
    s.run(S.Node(Scripted().save(), obs(0), 3.0, 0, 0.0, [], None))
    finishes = [t for t in s.trace if t['how'] == 'finish']
    assert finishes and all(t['detail'] == 'heal-drop' and not t['verified'] for t in finishes)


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


def visit_defects(seed: int, index: int) -> list:
    """Seeds 0 and 2: a wrong swing; seed 4: a missed bomb (and a wrong swing later); the second visits clean."""
    if index != 0:
        return []
    return {0: [{'k': 3, 'kind': 'wrong-swing'}], 2: [{'k': 5, 'kind': 'wrong-swing'}],
            4: [{'k': 2, 'kind': 'missed-bomb'}, {'k': 7, 'kind': 'wrong-swing'}]}.get(seed, [])


def fake_scan_game(calls, stop_at=None):
    def scan_game(task):
        _, _, rows, _, _ = task
        calls.append(rows[0]['seed'])
        if stop_at is not None and len(calls) == stop_at:
            raise S.Stopped('SIGTERM')
        return {'key': S.game_key(rows[0]), 'set': 'po', 'seed': rows[0]['seed'], 'replay': 'r', 'replay_sha1': 'x',
                'rows_file': None, 'seconds': 1.0,
                'visits': [{'step': 124, 'index': r['index'], 'room': '5x65', 'door': '5_65e', 'family': 'gibdo',
                            'frame_in': r['frame_in'], 'status': 'ok', 'baseline': 500, 'swings': 1, 'chances': 1,
                            'bombs': 1, 'defects': visit_defects(r['seed'], r['index'])}
                           for r in rows]}
    return scan_game


def scan_args(tmp_path, **kw):
    sample = tmp_path / 'sample.jsonl'
    sample.write_text(json.dumps({'kind': 'visit-sample', 'criteria_version': S.V.CRITERIA_VERSION}) + '\n')
    args = {'sample': str(sample), 'name': 'c1', 'work': str(tmp_path), 'route': 'd3first', 'jobs': 1,
            'limit': None, 'rooms': None, 'rewalk_left': None}
    return SimpleNamespace(**{**args, **kw})


def test_a_sample_of_another_criteria_version_is_refused(tmp_path):
    """A version-2 index's sample (no refused-treasure criterion) is refused by the scan: build it again."""
    sample = tmp_path / 'old.jsonl'
    sample.write_text(json.dumps({'kind': 'visit-sample', 'criteria_version': 2, 'sets': []}) + '\n')
    with pytest.raises(S.CorpusError, match='criteria version 2'):
        S.sample_tasks(sample, 'd3first')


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


def test_a_scan_goes_on_only_with_the_same_steps_rewalked_whole(tmp_path, monkeypatch, no_queue):
    monkeypatch.setattr(S, 'sample_tasks', lambda sample, route, rooms=None: games(3))
    calls = []
    monkeypatch.setattr(S, 'scan_game', fake_scan_game(calls))
    S.scan(scan_args(tmp_path, limit=1, rewalk_left=[273]))
    assert S.read_plan(tmp_path / 'c1')['rewalk_left'] == [273]
    with pytest.raises(S.CorpusError, match='rewalk-left'):
        S.scan(scan_args(tmp_path))
    S.scan(scan_args(tmp_path, rewalk_left=[273, 273]))
    assert calls == [0, 1, 2]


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
    needing = S.needing(tmp_path / 'c1')
    assert [(l['seed'], v['index']) for l, v in needing] == [(0, 0), (2, 0), (4, 0)]
    sample = [{'set': 'po', 'seed': s, 'index': i, 'replay': f'{s}.tfreplay', 'step': 124}
              for s in range(6) for i in range(2)]
    monkeypatch.setattr(S.V, 'read_sample', lambda path: ({'sets': []}, sample))
    monkeypatch.setattr(S, 'set_dirs', lambda header: {'po': '/sets'})
    monkeypatch.setattr(S, 'student_policy', lambda spec, route, step: ('gibdo@d3first', None, __file__, 'sample'))
    calls, firsts = [], []

    def rewalk_visit(task, stop=None, slow=()):
        row, defects_ = task[2], task[3]
        calls.append(row['seed'])
        firsts.append(min(d['k'] for d in defects_))
        if stop is not None and len(calls) == stop:
            raise S.Stopped('SIGTERM')
        line = {'key': S.visit_key(row), 'room': '5x65', 'baseline': 500, 'seconds': 2.0,
                'defects': sorted({d['kind'] for d in defects_})}
        if row['seed'] in slow:
            return {**line, 'status': 'over-budget'}
        return {**line, 'status': 'fixed', 'frames': 450 if row['seed'] != 4 else 520, 'over': -50,
                'corrections': {'bomb-masked': 1} if row['seed'] == 4 else {'swing-put-right': 1}}

    monkeypatch.setattr(S, 'rewalk_visit', lambda task: rewalk_visit(task, stop=2))
    args = SimpleNamespace(name='c1', work=str(tmp_path), student='T', jobs=1, limit=None, rooms=None,
                           estimate=False, retry=None, families=None, trace=False, **S.DEFAULTS)
    assert S.rewalk(args) == 143                     # SIGTERM in the second visit: one kept
    monkeypatch.setattr(S, 'rewalk_visit', lambda task: rewalk_visit(task, slow=(2,)))
    calls.clear()
    firsts.clear()
    no_queue.clear()
    assert S.rewalk(args) == 0
    assert calls == [2, 4] and firsts == [5, 2]      # seed 4 rewalked from its missed bomb, its first defect
    assert no_queue[0] == ('rewalk', 1, 3, 'visits') and no_queue[-1] == ('rewalk', 3, 3, 'visits')
    table = S.room_table(tmp_path / 'c1')[124]
    assert (table['needs'], table['fixed'], table['dropped:over-budget']) == (3, 2, 1)
    assert (table['defect:wrong-swing'], table['defect:missed-bomb']) == (3, 1)
    # The drop again, with a bigger budget: only it is rewalked, and its new line stands.
    monkeypatch.setattr(S, 'rewalk_visit', rewalk_visit)
    calls.clear()
    retry = SimpleNamespace(**{**vars(args), 'retry': ['over-budget'], 'budget_frames': 600_000})
    assert S.rewalk(retry) == 0
    assert calls == [2]
    table = S.room_table(tmp_path / 'c1')[124]
    assert (table['needs'], table['fixed']) == (3, 3)
    assert table['speed'] == {'fixed': 3, 'at_or_under': 2, 'over': 1, 'over_median': 20, 'over_p90': 20,
                              'over_max': 20, 'saved': 100}
    assert table['correction:bomb-masked'] == 1 and table['correction:swing-put-right'] == 2
    assert [k['budget_frames'] for k in S.read_plan(tmp_path / 'c1')['rewalk']['knobs']][-1] == 600_000
    with pytest.raises(S.CorpusError):               # another student on the same name: refused
        S.rewalk(SimpleNamespace(**{**vars(args), 'student': 'U'}))


def test_rooms_are_read_in_the_index_s_labels():
    assert S.parse_rooms(['5x65,ox2c', '0x77c', '5:0x26']) == {'5x65', '0x2c', '0x77c', '5x26'}
    assert S.parse_rooms(None) is None


def test_a_visit_that_raises_costs_only_itself(tmp_path, monkeypatch):
    """One visit of a game raises: it is `exception` (scanned again next run), the game's other visit keeps its rows."""
    monkeypatch.setattr(S.V, 'game_replay', lambda set_dir, replay: ({}, None))
    monkeypatch.setattr(S, 'sha1_file', lambda path: 'x')

    def scan_visit(row, route, replay, game, links, aids, rewalk_left=False):
        if row['index'] == 1:
            raise ValueError('a drifted machine')
        return {'step': row['step'], 'index': row['index'], 'status': 'ok', 'defects': []}, rows(3, 7)

    monkeypatch.setattr(S, 'scan_visit', scan_visit)
    line = S.scan_game(('d3first', '/sets', games(1)[0][2], str(tmp_path), frozenset()))
    assert [v['status'] for v in line['visits']] == ['ok', S.EXCEPTION]
    assert 'a drifted machine' in line['visits'][1]['detail']
    assert S.scanned_visits([line]) == {'po/0/0'}
    with np.load(tmp_path / line['rows_file']) as data:
        assert sorted(data.files) == ['0/actions', '0/mask', '0/obs/x']


# ------------------------------------------------------------------------------------------------ finish

def rows(n: int, value: int) -> dict:
    return {'actions': np.full((n, 3), value, np.int64), 'mask': np.ones((n, 143), bool),
            'obs/x': np.full((n, 2), value, np.float32)}


def finish_case(tmp_path, monkeypatch, recheck=lambda task: {'key': S.visit_key(task[2]), 'room': '5x65',
                                                             'ok': True}):
    """A work folder: 2 games, each a visit of steps 124 (5x65 E) and 123 (5x66 S); po/0's 5x65 visit had a missed
    bomb and was fixed (and rechecks as ``recheck`` says); the base's files as the converter would have written them
    from the same visits."""
    from triforce.demos import write_demos
    monkeypatch.setattr(S.jobs, 'require_job', lambda: None)
    monkeypatch.setattr(S.jobs, 'progress', lambda *a, **k: None)
    monkeypatch.setattr(S, 'set_dirs', lambda header: {'po': '/sets'})
    monkeypatch.setattr(S, 'recheck_visit', recheck)
    folder = tmp_path / 'c1'
    (folder / S.SCAN_ROWS).mkdir(parents=True)
    sample = tmp_path / 'sample.jsonl'
    sample.write_text('\n'.join(json.dumps(x) for x in [{'kind': 'visit-sample', 'sets': []},
                      *({'set': 'po', 'seed': s, 'index': i, 'step': 124 - i, 'replay': 'r'}
                        for s in (0, 1) for i in (0, 1))]))
    S.write_plan(folder, {'kind': S.KIND, 'name': 'c1', 'route': 'd3first', 'sample': str(sample),
                          'sample_sha1': S.sha1_file(sample), 'swing_check': S.swing_check_version(),
                          'ram_check': True, 'criteria_version': S.V.CRITERIA_VERSION})
    scanned_ = {(s, i): rows(3 + i + s, 10 * s + i) for s in (0, 1) for i in (0, 1)}
    for s in (0, 1):
        name = S.rows_name(f'po/{s}/0')
        S.write_npz(folder / S.SCAN_ROWS / name, {f'{i}/{k}': v for i in (0, 1) for k, v in scanned_[(s, i)].items()})
        S.Ledger(folder / S.SCAN_LEDGER).append({
            'key': f'po/{s}', 'set': 'po', 'seed': s, 'replay': f'{s}.tfreplay', 'replay_sha1': 'x', 'rows_file': name,
            'visits': [{'step': 124 - i, 'index': i, 'room': ['5x65', '5x66'][i], 'door': ['5_65e', '5_66s'][i],
                        'family': 'gibdo', 'frame_in': 100 * i, 'status': 'ok', 'baseline': 500, 'swings': 1,
                        'chances': 1, 'defects': [{'k': 1, 'kind': 'missed-bomb'}] if (s, i) == (0, 0) else []}
                       for i in (0, 1)]})
    fixed = rows(4, 99)
    S.write_npz(folder / S.REWALK_ROWS / S.rows_name('po/0/0'), fixed)
    S.Ledger(folder / S.REWALK_LEDGER).append({'key': 'po/0/0', 'status': 'fixed', 'frames': 520, 'baseline': 500,
                                               'room': '5x65', 'seconds': 1.0, 'corrections': {'bomb-masked': 1}})
    base = tmp_path / 'base'
    for i, door in ((0, '5_65e'), (1, '5_66s')):
        write_demos(base / f'mined-{door}.npz', S.concat([scanned_[(0, i)], scanned_[(1, i)]]))
    (base / 'mined-0_77c.npz').write_bytes(b'another step')
    args = SimpleNamespace(name='c1', work=str(tmp_path), base=str(base), install=False, allow_pending=False,
                           min_fixed=0.5, force=False, jobs=1, rerender=False, parity_only=False, as_name=None)
    return folder, base, scanned_, fixed, args


def test_finish_rechecks_and_replaces_the_rewritten_steps_file_and_keeps_the_others(tmp_path, monkeypatch):
    folder, base, scanned_, fixed, args = finish_case(tmp_path, monkeypatch)
    assert S.finish(args) == 0
    out = folder / S.CORPUS
    with np.load(out / 'mined-5_65e.npz') as data:   # po/0's fixed rows, then po/1's clean ones
        assert np.array_equal(data['actions'], np.concatenate([fixed['actions'], scanned_[(1, 0)]['actions']]))
    assert (out / 'mined-5_66s.npz').read_bytes() == (base / 'mined-5_66s.npz').read_bytes()
    assert (out / 'mined-0_77c.npz').read_bytes() == b'another step'
    manifest = json.loads((out / S.MANIFEST).read_text())
    assert (manifest['fixed'], manifest['hits'], manifest['base']['parity']) == (1, 0, {'checked': 2, 'differ': []})
    assert manifest['recheck'] == {'checked': 1, 'failed': []}
    assert manifest['replaced']['124'] == {'file': 'mined-5_65e.npz', 'rows': 8, 'visits': 2, 'to_rewrite': 1,
                                           'fixed': 1}
    assert manifest['frames']['over'] == 1 and manifest['frames']['over_max'] == 20     # slower than the original
    assert manifest['rooms']['124']['defect:missed-bomb'] == 1


def test_a_fixed_visit_that_fails_the_recheck_is_left_out(tmp_path, monkeypatch):
    """The recheck finds a spoiled bomb on the stored rows: refused without --force; forced, the step's file holds
    only its clean visits and the manifest names it."""
    def failing(task):
        return {'key': S.visit_key(task[2]), 'room': '5x65', 'ok': False, 'reason': 'bomb-spoiled', 'detail': ''}
    folder, _, scanned_, _, args = finish_case(tmp_path, monkeypatch, recheck=failing)
    with pytest.raises(S.CorpusError, match='failed the recheck'):
        S.finish(args)
    assert S.finish(SimpleNamespace(**{**vars(args), 'force': True})) == 0
    with np.load(folder / S.CORPUS / 'mined-5_65e.npz') as data:
        assert np.array_equal(data['actions'], scanned_[(1, 0)]['actions'])
    manifest = json.loads((folder / S.CORPUS / S.MANIFEST).read_text())
    assert manifest['recheck']['failed'] == ['po/0/0'] and manifest['fixed'] == 0


def test_finish_refuses_a_base_its_scan_does_not_match(tmp_path, monkeypatch):
    from triforce.demos import write_demos
    _, base, scanned_, _, args = finish_case(tmp_path, monkeypatch)
    write_demos(base / 'mined-5_66s.npz', scanned_[(0, 1)])       # one visit short: the converter dropped one
    with pytest.raises(S.CorpusError, match='differ from the base'):
        S.finish(args)
    assert S.finish(SimpleNamespace(**{**vars(args), 'force': True})) == 0


def test_finish_puts_a_visit_rewalked_whole_in_its_step_s_file(tmp_path, monkeypatch):
    """po/1's 5x66 visit left the recording (`--rewalk-left 123`): the converter dropped it, the scan kept it with no
    rows, the rewalk fixed it. Parity holds on the visits with rows; the step's file is po/0's scanned rows, then
    po/1's rewalked ones."""
    from triforce.demos import write_demos
    folder, base, scanned_, _, args = finish_case(tmp_path, monkeypatch)
    line = S.Ledger(folder / S.SCAN_LEDGER).lines()[1]
    line['visits'][1].update(defects=[{'k': 0, 'kind': S.LEFT, 'reason': 'diverged', 'detail': 'decision 1'}])
    S.Ledger(folder / S.SCAN_LEDGER).append(line)                  # the latest line of po/1 stands
    write_demos(base / 'mined-5_66s.npz', scanned_[(0, 1)])        # the converter dropped po/1's visit
    whole = rows(6, 77)
    S.write_npz(folder / S.REWALK_ROWS / S.rows_name('po/1/1'), whole)
    S.Ledger(folder / S.REWALK_LEDGER).append({'key': 'po/1/1', 'status': 'fixed', 'frames': 400, 'baseline': 568,
                                               'room': '5x66', 'seconds': 1.0, 'corrections': {}})
    assert S.finish(args) == 0
    with np.load(folder / S.CORPUS / 'mined-5_66s.npz') as data:
        assert np.array_equal(data['actions'], np.concatenate([scanned_[(0, 1)]['actions'], whole['actions']]))
    manifest = json.loads((folder / S.CORPUS / S.MANIFEST).read_text())
    assert manifest['base']['parity'] == {'checked': 2, 'differ': []}
    assert manifest['replaced']['123'] == {'file': 'mined-5_66s.npz', 'rows': 10, 'visits': 2, 'to_rewrite': 1,
                                           'fixed': 1}
    assert manifest['rooms']['123'][f'defect:{S.LEFT}'] == 1 and manifest['fixed'] == 2


def test_finish_copies_a_read_only_snapshot_and_runs_again(tmp_path, monkeypatch):
    """An installed snapshot's files are read-only: the copy is made writable, and a second finish replaces the
    first's corpus."""
    from triforce import store
    folder, base, _, _, args = finish_case(tmp_path, monkeypatch)
    store.make_readonly(base)
    try:
        assert S.finish(args) == 0
        assert S.finish(args) == 0
        assert (folder / S.CORPUS / S.MANIFEST).is_file()
    finally:
        store.make_writable(base)


def test_finish_rerenders_under_todays_observation_keeping_every_choice(tmp_path, monkeypatch):
    """2.0.6.0 (docs/bomb-proximity.md §9): the base is the converter's run on today's code (the same visits, actions
    and masks, other observations, wider); the fixed visit's replay gives its rows under today's observation. The
    rewritten step's file is the fixed visit's replayed rows, then po/1's rows cut from the new base; the corpus goes
    under the new name, its manifest saying the schema and where it came from."""
    from triforce.demos import write_demos
    folder, base, scanned_, fixed, args = finish_case(tmp_path, monkeypatch)
    today = {key: {**r, 'obs/x': np.full((len(r['actions']), 3), 500.0 + r['actions'][0, 0], np.float32)}
             for key, r in scanned_.items()}
    new_base = tmp_path / 'base14'
    for i, door in ((0, '5_65e'), (1, '5_66s')):
        write_demos(new_base / f'mined-{door}.npz', S.concat([today[(0, i)], today[(1, i)]]))
    replayed = {**fixed, 'obs/x': np.full((4, 3), 7.0, np.float32)}

    def recheck(task):
        if task[5] is not None:                                     # a rerender keeps the replay's rows
            S.write_npz(Path(task[5]), replayed)
        return {'key': S.visit_key(task[2]), 'room': '5x65', 'ok': True}
    monkeypatch.setattr(S, 'recheck_visit', recheck)
    monkeypatch.setattr(S, 'base_obs_problem', lambda base: None)
    rerender = SimpleNamespace(**{**vars(args), 'base': str(new_base), 'rerender': True, 'as_name': 'c2'})
    assert S.finish(rerender) == 0
    out = folder / f'{S.CORPUS}-c2'
    with np.load(out / 'mined-5_65e.npz') as data:
        assert np.array_equal(data['actions'], np.concatenate([fixed['actions'], scanned_[(1, 0)]['actions']]))
        assert np.array_equal(data['obs/x'], np.concatenate([replayed['obs/x'], today[(1, 0)]['obs/x']]))
    assert (out / 'mined-5_66s.npz').read_bytes() == (new_base / 'mined-5_66s.npz').read_bytes()
    manifest = json.loads((out / S.MANIFEST).read_text())
    assert (manifest['name'], manifest['rerender'], manifest['obs_schema']) == ('c2', {'from': 'c1'}, 14)
    assert manifest['base']['parity'] == {'checked': 2, 'differ': [], 'widened': {}}
    assert manifest['mask_widened'] == {}, 'nothing widened: the same masks'

    # Without --rerender the new base differs from the scan's rows; a base under another observation is refused.
    with pytest.raises(S.CorpusError, match='differ from the base'):
        S.finish(SimpleNamespace(**{**vars(rerender), 'rerender': False}))
    monkeypatch.setattr(S, 'base_obs_problem', lambda base: "mined-5_65e.npz's obs/link is (96,), today's (104,)")
    with pytest.raises(S.CorpusError, match="today's observation"):
        S.finish(rerender)


def test_the_parity_only_rerender_checks_the_steps_a_base_holds(tmp_path, monkeypatch):
    """One door converted first (docs/bomb-proximity.md §9's plan, step 1): its parity holds and nothing is written; a
    mask the code no longer reproduces fails it."""
    from triforce.demos import write_demos
    folder, _, scanned_, _, args = finish_case(tmp_path, monkeypatch)
    monkeypatch.setattr(S, 'base_obs_problem', lambda base: None)
    one = tmp_path / 'one'
    write_demos(one / 'mined-5_66s.npz', S.concat([scanned_[(0, 1)], scanned_[(1, 1)]]))
    check = SimpleNamespace(**{**vars(args), 'base': str(one), 'rerender': True, 'parity_only': True})
    assert S.finish(check) == 0 and not (folder / S.CORPUS).exists()
    other = {**scanned_[(1, 1)], 'mask': np.zeros_like(scanned_[(1, 1)]['mask'])}
    write_demos(one / 'mined-5_66s.npz', S.concat([scanned_[(0, 1)], other]))
    assert S.finish(check) == 1
    with pytest.raises(S.CorpusError, match='--parity-only'):
        S.finish(SimpleNamespace(**{**vars(check), 'rerender': False}))


def test_a_rerender_puts_a_visit_rewalked_whole_after_its_steps_base_rows(tmp_path, monkeypatch):
    """po/1's 5x66 visit left the recording and was rewalked whole: the converter dropped it, so the base's file of
    step 123 holds po/0's visit alone; the rerendered file is po/0's base rows, then po/1's replayed rows (no base rows
    consumed for it). A base whose rows are not the scan's visits is refused, never cut wrong."""
    from triforce.demos import write_demos
    folder, _, scanned_, _, args = finish_case(tmp_path, monkeypatch)
    line = S.Ledger(folder / S.SCAN_LEDGER).lines()[1]
    line['visits'][1].update(defects=[{'k': 0, 'kind': S.LEFT, 'reason': 'diverged', 'detail': 'decision 1'}])
    S.Ledger(folder / S.SCAN_LEDGER).append(line)
    S.write_npz(folder / S.REWALK_ROWS / S.rows_name('po/1/1'), rows(6, 77))
    S.Ledger(folder / S.REWALK_LEDGER).append({'key': 'po/1/1', 'status': 'fixed', 'frames': 400, 'baseline': 568,
                                               'room': '5x66', 'seconds': 1.0, 'corrections': {}})
    today = {key: {**r, 'obs/x': np.full((len(r['actions']), 3), 500.0, np.float32)} for key, r in scanned_.items()}
    new_base = tmp_path / 'base14'
    write_demos(new_base / 'mined-5_65e.npz', S.concat([today[(0, 0)], today[(1, 0)]]))
    write_demos(new_base / 'mined-5_66s.npz', today[(0, 1)])

    def recheck(task):                       # the replay's rows: the stored choices, today's observation
        with np.load(task[3]) as stored:
            again = {**{k: stored[k] for k in stored.files}, 'obs/x': np.full((len(stored['actions']), 3), 9.0,
                                                                               np.float32)}
        S.write_npz(Path(task[5]), again)
        return {'key': S.visit_key(task[2]), 'room': '5x66', 'ok': True}
    monkeypatch.setattr(S, 'recheck_visit', recheck)
    monkeypatch.setattr(S, 'base_obs_problem', lambda base: None)
    rerender = SimpleNamespace(**{**vars(args), 'base': str(new_base), 'rerender': True, 'as_name': 'c2'})
    assert S.finish(rerender) == 0
    with np.load(folder / f'{S.CORPUS}-c2' / 'mined-5_66s.npz') as data:
        assert np.array_equal(data['actions'], np.concatenate([scanned_[(0, 1)]['actions'], rows(6, 77)['actions']]))
        assert np.array_equal(data['obs/x'], np.concatenate([today[(0, 1)]['obs/x'], np.full((6, 3), 9.0)]))

    # Forced past parity, a base one visit short is refused where it is cut.
    write_demos(new_base / 'mined-5_65e.npz', today[(1, 0)])
    with pytest.raises(S.CorpusError, match="are not visit|the base holds"):
        S.finish(SimpleNamespace(**{**vars(rerender), 'force': True}))


def test_a_rerender_base_must_hold_todays_observation_in_every_file(tmp_path):
    """`base_obs_problem` on real layouts: today's widths pass; a file one block narrower (schema 13's `link`), one
    missing a key, or one that is no demonstration file is named."""
    from triforce import _native
    from triforce.demos import write_demos
    today = {('mask' if k == 'action_mask' else f'obs/{k}'): np.zeros((1, *spec['shape']),
                                                                       bool if k == 'action_mask' else np.float32)
             for k, spec in _native.OBS_SPEC.items()}
    today['actions'] = np.zeros((1, 3), np.int64)
    base = tmp_path / 'base'
    write_demos(base / 'mined-a.npz', today)
    assert S.base_obs_problem(base) is None
    write_demos(base / 'mined-b.npz', {**today, 'obs/link': np.zeros((1, 96), np.float32)})
    assert "mined-b.npz's obs/link is (96,), today's (104,)" == S.base_obs_problem(base)
    write_demos(base / 'mined-b.npz', {k: v for k, v in today.items() if k != 'obs/entity_wizzrobe'})
    assert S.base_obs_problem(base) == 'mined-b.npz has no obs/entity_wizzrobe'
    (base / 'mined-b.npz').write_bytes(b'not a demonstration')
    assert 'mined-b.npz is no demonstration file' in S.base_obs_problem(base)
    assert S.base_obs_problem(tmp_path / 'empty') is not None


# The Burn Unit's BOMB columns at 5x66 (Stage1Run206, Dec 20): on in today's masks, off when the scan stored them.
BURN = [4, 43, 44, 45, 46]


def narrowed(r: dict, columns=BURN) -> dict:
    """``r`` with the mask's ``columns`` off: rows stored before a rule offered more."""
    return {**r, 'mask': r['mask'] & ~np.isin(np.arange(r['mask'].shape[1]), columns)}


def test_a_rerender_accepts_a_mask_that_only_allows_more():
    """`choices_differ` (the recheck's and parity's comparison under `--rerender`): today's mask wider than the stored
    one on the same actions passes, its rows and columns counted; the same mask passes with nothing counted; a column
    turned off, a changed action or another mask shape fails."""
    stored, today = narrowed(rows(4, 1)), rows(4, 1)
    assert S.choices_differ(stored, today) == (None, {'rows': 4, 'columns': BURN})
    half = {**today, 'mask': today['mask'].copy()}
    half['mask'][2:, BURN] = False                                  # only two rows widened
    assert S.choices_differ(stored, half) == (None, {'rows': 2, 'columns': BURN})
    assert S.choices_differ(today, today) == (None, {})
    why, more = S.choices_differ(today, narrowed(today, [7]))
    assert why == "today's mask turns off columns [7]" and more == {}
    why, _ = S.choices_differ(stored, {**today, 'mask': today['mask'] & ~np.isin(np.arange(143), [7])})
    assert why == "today's mask turns off columns [7]", 'widened elsewhere does not excuse a column turned off'
    assert S.choices_differ(stored, {**today, 'actions': rows(4, 2)['actions']})[0] == 'the actions differ'
    assert S.choices_differ(stored, {**today, 'mask': np.ones((4, 144), bool)})[0] == 'the masks differ in shape'


def test_a_rerender_counts_the_widened_masks_by_step_in_its_manifest(tmp_path, monkeypatch):
    """The scan stored step 124's rows (5x65) with the Burn Unit's columns off; today's base has them on, and the fixed
    visit's replay too: the corpus is written, the manifest's `mask_widened` counting the scan's 7 rows and the fixed
    visit's 4 at step 124 with their columns. A base that turns a stored column off still fails parity."""
    from triforce.demos import write_demos
    folder, _, scanned_, fixed, args = finish_case(tmp_path, monkeypatch)
    for s in (0, 1):
        stored = {0: narrowed(scanned_[(s, 0)]), 1: scanned_[(s, 1)]}
        S.write_npz(folder / S.SCAN_ROWS / S.rows_name(f'po/{s}/0'),
                    {f'{i}/{k}': v for i, r in stored.items() for k, v in r.items()})
    S.write_npz(folder / S.REWALK_ROWS / S.rows_name('po/0/0'), narrowed(fixed))
    today = {key: {**r, 'obs/x': np.full((len(r['actions']), 3), 500.0, np.float32)} for key, r in scanned_.items()}
    new_base = tmp_path / 'base14'
    for i, door in ((0, '5_65e'), (1, '5_66s')):
        write_demos(new_base / f'mined-{door}.npz', S.concat([today[(0, i)], today[(1, i)]]))

    def recheck(task):                       # the replay: the stored actions, today's wider mask
        with np.load(task[3]) as stored:
            again = {**{k: stored[k] for k in stored.files}, 'mask': np.ones_like(stored['mask']),
                     'obs/x': np.full((len(stored['actions']), 3), 9.0, np.float32)}
        why, more = S.choices_differ({'actions': again['actions'], 'mask': narrowed(again)['mask']}, again)
        assert why is None
        S.write_npz(Path(task[5]), again)
        return {'key': S.visit_key(task[2]), 'room': '5x65', 'ok': True, 'widened': more}
    monkeypatch.setattr(S, 'recheck_visit', recheck)
    monkeypatch.setattr(S, 'base_obs_problem', lambda base: None)
    rerender = SimpleNamespace(**{**vars(args), 'base': str(new_base), 'rerender': True, 'as_name': 'c2'})
    assert S.finish(rerender) == 0
    manifest = json.loads((folder / f'{S.CORPUS}-c2' / S.MANIFEST).read_text())
    assert manifest['base']['parity'] == {'checked': 2, 'differ': [], 'widened': {'124': {'rows': 7, 'columns': BURN}}}
    assert manifest['mask_widened'] == {'124': {'rows': 11, 'fixed_visits': 1, 'columns': BURN}}
    with np.load(folder / f'{S.CORPUS}-c2' / 'mined-5_65e.npz') as data:
        assert data['mask'].all(), "the corpus holds today's masks"

    # Today's base turning a stored column off: refused, a parity difference.
    write_demos(new_base / 'mined-5_66s.npz', S.concat([narrowed(today[(0, 1)], [7]), today[(1, 1)]]))
    with pytest.raises(S.CorpusError, match='differ from the base'):
        S.finish(rerender)

"""A teacher's health by checkpoint (``triforce.lab.health``, docs/lab.md "A teacher's health"): on synthetic training
metrics a late collapse is flagged and the last healthy checkpoint named, a dip that recovers flags only the
checkpoints inside it, a run still learning and binomial or heavy-tailed noise flag nothing, a sparse room's late
collapse is caught or reported as not judged; the gate refuses a flagged (and where asked an unjudged) teacher unless
its key is allowed, judging only the keys it serves, a cache by the run and iteration it recorded, a stale
``health.json`` again; training logs the long-episode counts by start room."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from triforce import eval_batch, judge, manifest, metrics, paths, store
from triforce.lab import health, train

FAMILY = 'boss-aquamentus@d3first'
GROUP = 'boss-aquamentus'
CHECKPOINTS = tuple(range(30, 301, 30))


def _write_run(folder, iterations: int, rooms: dict, checkpoints=(), seed: int = 0, waste=None, family=FAMILY,
               rollback=None):
    """A lab run's ``metrics.jsonl`` (``family/<family>/...`` numbers as ``triforce.metrics`` logs them) and numbered
    checkpoints.  ``rooms``: room -> f(iteration) giving a dict: ``episodes`` (a Poisson mean), ``success``, and the
    shares ``long`` (the long tail, after-kill and aimless counts), or a gen1-style mean ``tail`` (frames, or a
    callable of the iteration's episodes and failures giving it); ``waste``: f(iteration) giving the family's
    ``waste_frames_per_episode`` (gen1's)."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    prefix = f'family/{family}/'
    lines = []
    for iteration in range(1, iterations + 1):
        line = {'iteration': iteration, 'steps': iteration * 4096}
        if rollback is not None:
            line[health.ROLLBACK_KEY] = float(rollback(iteration))
        total = 0
        for room, plan in rooms.items():
            numbers = plan(iteration)
            episodes = int(rng.poisson(numbers['episodes']))
            if not episodes:
                continue
            total += episodes
            successes = int(rng.binomial(episodes, numbers['success']))
            line[f'{prefix}room/{room}/S/episodes'] = float(episodes)
            line[f'{prefix}room/{room}/S/success_rate'] = successes / episodes
            if 'long' in numbers:
                for key, base in (('linger/room/{}/long_tail_episodes', 'linger/room/{}/episodes'),
                                  ('linger/room/{}/long_after_kill_episodes', 'linger/room/{}/kill_episodes'),
                                  ('aimless/room/{}/long_episodes', 'aimless/room/{}/episodes')):
                    line[prefix + base.format(room)] = float(episodes)
                    line[prefix + key.format(room)] = float(rng.binomial(episodes, numbers['long']))
            if 'tail' in numbers:
                tail = numbers['tail']
                line[f'{prefix}linger/room/{room}/tail_frames'] = float(
                    tail(episodes, episodes - successes, rng) if callable(tail) else tail)
        line[f'{prefix}episodes'] = float(total)
        if waste is not None:
            line[f'{prefix}waste_frames_per_episode'] = float(waste(iteration))
        lines.append(json.dumps(line))
    (folder / 'metrics.jsonl').write_text('\n'.join(lines) + '\n')
    (folder / 'ckpt.pt').write_bytes(b'final')
    for iteration in checkpoints:
        numbered = folder / 'checkpoints' / f'it{iteration:06d}'
        numbered.mkdir(parents=True)
        (numbered / 'ckpt.pt').write_bytes(b'numbered')
    return folder


def _steady(episodes=20, success=0.9, long=0.05):
    return lambda iteration: {'episodes': episodes, 'success': success, 'long': long}


def _collapsing(start: int, end: int = 10 ** 9, episodes=20):
    """A boss room: 0.9 success and few long episodes, then from ``start`` to ``end`` Link wanders after the kill."""
    def plan(iteration):
        if start <= iteration <= end:
            return {'episodes': episodes // 2, 'success': 0.2, 'long': 0.8}
        return {'episodes': episodes, 'success': 0.9, 'long': 0.05}
    return plan


def _flagged_share(judged: dict, first: int) -> float:
    late = [verdict for it, verdict in judged['checkpoints'].items() if it >= first]
    return sum(verdict['healthy'] is False for verdict in late) / len(late)


def test_a_late_collapse_is_flagged_and_the_last_healthy_checkpoint_named(tmp_path):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281), '7:0x2a': _steady()}, CHECKPOINTS)
    judged = health.judge_run(run)
    assert judged['final'] == 300 and judged['verdict'] == 'flagged'
    flags = judged['checkpoints'][300]['flags']
    assert {f['metric'] for f in flags} == {'success', 'long_tail', 'long_after_kill', 'long_aimless'}
    assert {f['room'] for f in flags} == {'1:0x35'}            # the other room stayed healthy
    assert judged['last_healthy'] == 270
    assert all(judged['checkpoints'][it]['healthy'] for it in (120, 150, 180, 210, 240, 270))
    assert judged['checkpoints'][60]['healthy'] is None         # in the run's first 30%: no level yet
    # health.json round-trips, and a checkpoint is judged where its run's metrics are
    health.write_health(run, judged)
    assert health.read_health(run)['checkpoints'][270]['healthy']
    final = health.checkpoint_health(run / 'ckpt.pt')
    assert (final['state'], final['iteration'], final['last_healthy'], final['source']) == \
           ('flagged', 300, 270, health.HEALTH_NAME)
    assert final['last_healthy_checkpoint'] == str(run / 'checkpoints' / 'it000270' / 'ckpt.pt')
    assert health.checkpoint_health(run / 'checkpoints' / 'it000270' / 'ckpt.pt')['state'] == 'healthy'


def test_a_dip_that_recovers_flags_only_the_checkpoints_inside_it(tmp_path):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(225, 250), '7:0x2a': _steady()}, CHECKPOINTS)
    judged = health.judge_run(run)
    assert judged['verdict'] == 'healthy' and judged['last_healthy'] == 300
    assert not judged['checkpoints'][240]['healthy']
    assert judged['checkpoints'][270]['healthy'] and judged['checkpoints'][210]['healthy']


def test_a_run_still_learning_is_never_flagged(tmp_path):
    """Its level is the best so far: success climbing from 0.2 to 0.95 over the whole run is no collapse (against the
    run's best over all its iterations gen1's digdogger, gleeok and rooms read as flagged at 16-58% of their late
    iterations)."""
    climbing = lambda iteration: {'episodes': 20, 'success': 0.2 + 0.75 * iteration / 600, 'long': 0.3 - 0.25 *
                                  iteration / 600}
    run = _write_run(tmp_path / 'run', 600, {'1:0x35': climbing}, range(60, 601, 60))
    judged = health.judge(health.read_series(run / 'metrics.jsonl'), range(181, 601))
    assert _flagged_share(judged, 181) == 0.0


def test_binomial_noise_alone_flags_nothing_after_the_first_30_percent(tmp_path):
    """A sparse room (3 episodes an iteration at 50%) beside a busy one, at every iteration of five seeds."""
    for seed in range(5):
        run = _write_run(tmp_path / f'run{seed}', 600, {'6:0x3a': _steady(3, 0.5, 0.2), '9:0x17': _steady()},
                         seed=seed)
        judged = health.judge(health.read_series(run / 'metrics.jsonl'), range(181, 601))
        assert _flagged_share(judged, 181) == 0.0, seed


def test_a_heavy_tailed_mean_tail_flags_few_iterations(tmp_path):
    """gen1's means (no long-episode counts): a room at 0.9 success whose failures end ~3,000 frames after their last
    progress, ~10 episodes an iteration; the windowed mean moves with a few timeouts, and the median-anchored rule
    flags at most a few percent of the late iterations (the lower-quartile anchor flagged wallmaster 7x0d in 84 of
    550 windows)."""
    def tail(episodes, failures, rng):
        return (failures * rng.normal(3000, 600) + (episodes - failures) * 10) / episodes
    for seed in range(3):
        run = _write_run(tmp_path / f'run{seed}', 600, {'7:0x0d': lambda it: {'episodes': 10, 'success': 0.9,
                                                                              'tail': tail}}, seed=seed)
        series = health.read_series(run / 'metrics.jsonl')
        assert set(series.subjects[0].sums) == {'success', 'tail'}
        judged = health.judge(series, range(181, 601))
        assert _flagged_share(judged, 181) <= 0.03, seed


def test_a_sparse_rooms_late_collapse_is_caught_and_a_sparser_room_reported_unjudged(tmp_path):
    """A room of 0.5 episodes an iteration widens its window (20 episodes in up to 100 iterations) and its late
    collapse is flagged; a room of 0.05 an iteration has no 20 episodes even then: listed as not judged, never
    silently healthy."""
    def sparse(iteration):
        return {'episodes': 0.5, 'success': 0.1 if iteration > 320 else 0.9, 'long': 0.05}
    rooms = {'4:0x13': sparse, '8:0x3c': _steady(), '9:0x52': _steady(0.05)}
    run = _write_run(tmp_path / 'run', 400, rooms, range(40, 401, 40))
    judged = health.judge_run(run)
    final = judged['checkpoints'][400]
    assert {f['room'] for f in final['flags']} == {'4:0x13'}
    assert [u['room'] for u in final['unjudged']] == ['9:0x52']
    record = health.checkpoint_health(run / 'ckpt.pt')
    assert record['unjudged'] == [f'{FAMILY} 9:0x52'] and 'not judged' in health.teacher_line(FAMILY, record)
    assert 'not judged (1)' in health.report(judged)


def test_a_window_holds_the_episodes_nearest_the_checkpoint_and_widens_for_a_sparse_room():
    """The shortest run of iterations holding ``episodes``, at most ``window``; under ``MIN_EPISODES`` it widens to
    ``MAX_WINDOW`` iterations."""
    busy = health.Subject(FAMILY, '1:0x35', np.full(50, 10.0), {'success': np.full(50, 9.0)},
                          {'success': np.full(50, 10.0)})
    found = health.windows(busy, window=30, episodes=100)
    assert (found.start[49], found.episodes[49]) == (40, 100.0)
    assert found.value('success')[49] == pytest.approx(0.9)
    sparse = health.Subject(FAMILY, '4:0x13', np.full(150, 0.5), {}, {})
    found = health.windows(sparse, window=30, episodes=100)
    assert (found.start[149], found.episodes[149]) == (110, 20.0)


def test_a_run_before_the_long_episode_counts_is_judged_on_its_means(tmp_path):
    """gen1's runs log the rows' waste a family (``waste_frames_per_episode``) and the mean tail, not the long counts:
    the Aquamentus teacher's waste rose from ~12 to ~1,460 frames after its collapse."""
    rooms = {'1:0x35': lambda it: {'episodes': 20, 'success': 0.9, 'tail': 20}}
    run = _write_run(tmp_path / 'run', 300, rooms, CHECKPOINTS, waste=lambda it: 1400 if it > 285 else 12)
    judged = health.judge_run(run)
    flag, = judged['checkpoints'][300]['flags']
    assert (flag['room'], flag['metric']) == (health.FAMILY_WIDE, 'aimless')
    assert judged['last_healthy'] == 270


def test_the_gate_refuses_a_flagged_teacher_unless_its_key_is_allowed(tmp_path, capsys):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    teachers = {FAMILY: str(run / 'ckpt.pt')}
    message = r'boss-aquamentus@d3first: flagged at it300 .*last healthy: it270 \(' + re.escape(
        str(run / 'checkpoints' / 'it000270'))
    with pytest.raises(health.Unhealthy, match=message):
        health.check_teachers(teachers)
    record = health.check_teachers(teachers, allowed=[FAMILY])[FAMILY]
    assert (record['state'], record['allowed']) == ('flagged', True)
    assert 'teacher boss-aquamentus@d3first: flagged (allowed) at it300' in capsys.readouterr().out
    healthy = health.check_teachers({FAMILY: str(run / 'checkpoints' / 'it000270' / 'ckpt.pt')})[FAMILY]
    assert (healthy['state'], healthy['iteration']) == ('healthy', 270)
    with pytest.raises(health.Unhealthy, match='no teacher of that name'):
        health.check_allowed(['zol@d3first'], [FAMILY])
    # a run without metrics is unjudged: printed, passed by a report, refused where the consumer asks
    bare = tmp_path / 'bare'
    bare.mkdir()
    (bare / 'ckpt.pt').write_bytes(b'x')
    assert health.check_teachers({'zol': str(bare / 'ckpt.pt')})['zol']['state'] == 'unjudged'
    assert 'teacher zol: unjudged' in capsys.readouterr().out
    with pytest.raises(health.Unhealthy, match='cannot be judged'):
        health.check_teachers({'zol': str(bare / 'ckpt.pt')}, refuse_unjudged=True)
    assert health.check_teachers({'zol': str(bare / 'ckpt.pt')}, ['zol'], refuse_unjudged=True)['zol']['allowed']
    # a report refuses nothing
    assert health.check_teachers(teachers, refuse_flagged=False)[FAMILY]['state'] == 'flagged'


def test_a_group_teacher_is_judged_on_the_keys_it_serves(tmp_path):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    other = health.checkpoint_health(run / 'ckpt.pt', ['zol@d3first'])
    assert other['state'] == 'flagged'      # no family of that name in the run: every family counts
    lines = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    for line in lines:      # a second family in the run, healthy
        line.update({'family/zol@d3first/room/0:0x77/S/episodes': 20.0,
                     'family/zol@d3first/room/0:0x77/S/success_rate': 0.95})
    (run / 'metrics.jsonl').write_text(''.join(json.dumps(line) + '\n' for line in lines))
    assert health.checkpoint_health(run / 'ckpt.pt', ['zol@d3first'])['state'] == 'healthy'
    assert health.checkpoint_health(run / 'ckpt.pt', [FAMILY])['state'] == 'flagged'


def test_a_checkpoint_run_is_judged_by_its_parents_metrics(tmp_path):
    """``store.checkpoint_run``'s ``FAMILY/RUN-itNNNNNN``: its ``run.json`` names the parent and the iteration."""
    parent = _write_run(tmp_path / 'fam' / 's1', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    made = tmp_path / 'fam' / 's1-it000270'
    made.mkdir()
    (made / 'ckpt.pt').write_bytes(b'numbered')
    (made / 'run.json').write_text(json.dumps({'checkpoint': {'parent': 'fam/s1', 'iteration': 270}}))
    assert health.locate(made / 'ckpt.pt') == (parent, 270)
    assert health.checkpoint_health(made)['state'] == 'healthy'


def test_a_stale_health_json_is_judged_again(tmp_path):
    """``health.json`` is used only when written with today's settings: one of other settings (a sealed run's, from
    before a recalibration) is judged again from the run's metrics."""
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    judged = health.judge_run(run)
    forged = {**judged, 'settings': {**judged['settings'], 'success_margin': 0.5},
              'checkpoints': {**judged['checkpoints'], 300: {**judged['checkpoints'][300], 'healthy': True,
                                                             'flags': []}}}
    health.write_health(run, forged)
    record = health.checkpoint_health(run / 'ckpt.pt')
    assert record['state'] == 'flagged'
    assert record['source'] == f'metrics.jsonl ({health.HEALTH_NAME} of other settings)'
    health.write_health(run, {**forged, 'settings': judged['settings']})
    assert health.checkpoint_health(run / 'ckpt.pt')['state'] == 'healthy'      # today's settings: trusted


def test_an_ended_run_judged_again_is_read_from_the_store_until_its_metrics_or_a_setting_change(shared, tmp_path,
                                                                                               monkeypatch):
    """An ended run whose ``health.json`` is of other settings (every sealed run's from before a recalibration; the
    run itself is read-only) is judged from its metrics once: the store keeps the verdicts (its derived values, under
    the run's folder, its metrics' SHA-256, its checkpoints, the settings and the judge's own source), a later process
    reads them, and a changed setting, judge or metrics file misses them."""
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    (run / 'train_summary.json').write_text(json.dumps({'status': 'completed', 'iterations': 300}))
    judged = health.judge_run(run)
    health.write_health(run, {**judged, 'settings': {**judged['settings'], 'schema': health.SCHEMA - 1}})
    judge_run, calls = health.judge_run, []
    monkeypatch.setattr(health, 'judge_run', lambda *a, **k: calls.append(a[0]) or judge_run(*a, **k))

    def later(iteration=None):          # a later process: nothing remembered but what the store keeps
        health._again.cache_clear()     # pylint: disable=protected-access
        health._judged.cache_clear()    # pylint: disable=protected-access
        return health.run_health(run, iteration)

    first = later()
    assert len(calls) == 1 and first['state'] == 'flagged' and first['last_healthy'] == 270
    assert first['source'] == f'metrics.jsonl ({health.HEALTH_NAME} of other settings)'
    assert store.derived(health.CACHE_KIND, health.cache_key(run))['health']['final'] == 300
    again = later()
    assert len(calls) == 1                                  # read, not judged
    assert re.fullmatch(rf'metrics\.jsonl \({health.HEALTH_NAME} of other settings; judged \w+ \d+ \d\d:\d\d, kept '
                        r'by the store\)', again['source'])
    assert {**again, 'source': None} == {**first, 'source': None}
    assert later(270)['state'] == 'healthy' and len(calls) == 1      # its numbered checkpoints too
    assert later(275)['state'] == 'healthy' and len(calls) == 2      # another iteration: judged for itself, not kept
    assert len(calls) == 2 and later()['state'] == 'flagged' and len(calls) == 2
    monkeypatch.setattr(health, 'SUCCESS_MARGIN', 0.2)                # a changed setting: another key
    assert later()['state'] == 'flagged' and len(calls) == 3
    assert later()['state'] == 'flagged' and len(calls) == 3
    monkeypatch.setattr(health, 'SUCCESS_MARGIN', 0.15)
    assert later()['state'] == 'flagged' and len(calls) == 3          # the first key again
    # the judge's own source is part of the key: an edit to lab/health.py misses whether or not SCHEMA was bumped
    assert health.source_digest() == hashlib.sha256(Path(health.__file__).read_bytes()).hexdigest()
    source_digest, key = health.source_digest, health.cache_key(run)
    monkeypatch.setattr(health, 'source_digest', lambda: 'the digest of an edited lab/health.py')
    assert health.cache_key(run) != key
    assert later()['state'] == 'flagged' and len(calls) == 4
    assert later()['state'] == 'flagged' and len(calls) == 4
    monkeypatch.setattr(health, 'source_digest', source_digest)
    assert health.cache_key(run) == key and later()['state'] == 'flagged' and len(calls) == 4
    with open(run / 'metrics.jsonl', 'a', encoding='utf-8') as file:  # a changed metrics file: another key
        file.write(json.dumps({'iteration': 301, 'steps': 301 * 4096}) + '\n')
    assert later()['iteration'] == 301 and len(calls) == 5
    # a run still training (no train_summary.json) is judged every time and nothing is kept; no store, the same
    (run / 'train_summary.json').unlink()
    assert later()['iteration'] == 301 and later()['iteration'] == 301 and len(calls) == 7


def _cache(tmp_path, recorded: list, keys=(FAMILY,)):
    cache = tmp_path / 'cache'
    cache.mkdir(exist_ok=True)
    (cache / 'cache.json').write_text(json.dumps({'keys': list(keys), 'recorded': recorded}))
    return cache


def test_a_cache_is_judged_by_the_run_and_iteration_its_recording_recorded(tmp_path):
    """Not by its teacher's name as resolved today (a slot whose pointer moved names another run)."""
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    at = lambda it: {'key': FAMILY, 'source': 'resets', 'teacher': 'boss-aquamentus@d3first',
                     'teacher_health': {'run': str(run), 'iteration': it, 'state': 'healthy'}}
    record = health.check_cache(_cache(tmp_path, [at(270)]))[FAMILY]
    assert (record['state'], record['iteration'], record['teacher']) == ('healthy', 270, f'{run}@it270')
    # two recordings of one key, one by the collapsed final: the key reads flagged, both listed
    with pytest.raises(health.Unhealthy, match='--rehearse'):
        health.check_cache(_cache(tmp_path, [at(270), {**at(300), 'source': 'entries'}]))
    record = health.check_cache(_cache(tmp_path, [at(270), {**at(300), 'source': 'entries'}]), allowed=[FAMILY])
    assert record[FAMILY]['state'] == 'flagged' and len(record[FAMILY]['teachers']) == 2
    # the sources filter judges only the sources trained on
    assert health.check_cache(_cache(tmp_path, [at(270), {**at(300), 'source': 'entries'}]),
                              sources=['resets'])[FAMILY]['state'] == 'healthy'
    # an old cache's entry: its name (a run dir here); none named: unjudged, refused where asked
    with pytest.raises(health.Unhealthy, match='flagged at it300'):
        health.check_cache(_cache(tmp_path, [{'key': FAMILY, 'source': 'resets', 'teacher': str(run)}]))
    with pytest.raises(health.Unhealthy, match='cannot be judged'):
        health.check_cache(_cache(tmp_path, [{'key': FAMILY, 'source': 'resets', 'teacher': None}]),
                           refuse_unjudged=True)


def test_lab_train_refuses_a_flagged_or_unjudged_teacher_and_skips_a_weight_0_key(tmp_path):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    bare = tmp_path / 'bare'
    bare.mkdir()
    (bare / 'ckpt.pt').write_bytes(b'x')
    args = argparse.Namespace(allow_unhealthy_teacher=[], rehearse=None)
    with pytest.raises(train.Refused, match='--allow-unhealthy-teacher boss-aquamentus@d3first'):
        train.judge_teachers(args, {FAMILY: str(run / 'ckpt.pt')}, None, {})
    with pytest.raises(train.Refused, match='zol@d3first: unjudged'):
        train.judge_teachers(args, {'zol@d3first': str(bare / 'ckpt.pt')}, None, {})
    judged = train.judge_teachers(args, {FAMILY: str(run / 'ckpt.pt')}, None, {FAMILY: 0.0})
    assert judged['teachers'] is None       # its teacher term is off: not judged, not refused
    args.allow_unhealthy_teacher = [FAMILY]
    judged = train.judge_teachers(args, {FAMILY: str(run / 'ckpt.pt')}, None, {})
    assert judged['teachers'][FAMILY]['allowed'] and judged['allowed'] == [FAMILY]
    # a rehearsed cache whose recorded teacher collapsed is refused the same way, a key with no teacher too
    cache = _cache(tmp_path, [{'key': FAMILY, 'source': 'resets', 'teacher': str(run)},
                              {'key': 'zol@d3first', 'source': 'resets', 'teacher': None}], (FAMILY, 'zol@d3first'))
    args = argparse.Namespace(allow_unhealthy_teacher=[], rehearse=str(cache))
    with pytest.raises(train.Refused, match='--rehearse'):
        train.judge_teachers(args, None, [FAMILY], {})
    with pytest.raises(train.Refused, match='zol@d3first: unjudged'):
        train.judge_teachers(args, None, ['zol@d3first'], {})
    args.allow_unhealthy_teacher = ['zol@d3first']
    assert train.judge_teachers(args, None, ['zol@d3first'], {})['rehearse']['zol@d3first']['state'] == 'unjudged'


def test_the_override_and_the_verdicts_are_no_part_of_the_compared_recipe():
    """A run started before the gate (no ``arguments.allow_unhealthy_teacher``) resumes: the override is a gate's,
    not the recipe's (``manifest.RUN_PATHS``), and the verdicts sit in ``run.json`` beside the manifest."""
    mine = {'schema': 1, 'arguments': {'seed': 1, 'allow_unhealthy_teacher': ['zol@d3first']}}
    before = {'schema': 1, 'arguments': {'seed': 1}}
    assert manifest.same_recipe(mine, before) == ([], [])
    # the frozen stop's switch too (Dec 22): it changes where a frozen run ends, not what trains
    mine = {'schema': 1, 'arguments': {'seed': 1, 'no_frozen_stop': True}}
    assert manifest.same_recipe(mine, before) == ([], [])


def test_a_run_that_recorded_the_servers_old_settings_still_resumes():
    """Until Dec 26 a run recorded the server's batch window and staged copy (``training.serve``): speed, not the recipe.
    What the server still records is compared."""
    now = {'forward': 'graphs', 'device': 'cuda', 'half': False, 'hits': False}
    mine = {'schema': 1, 'training': {'serve': now}}
    before = {'schema': 1, 'training': {'serve': {**now, 'gather': 0.001, 'staged': True}}}
    assert manifest.same_recipe(mine, before) == manifest.same_recipe(before, mine) == ([], [])
    before['training']['serve']['forward'] = 'eager'
    assert [entry['path'] for entry in manifest.same_recipe(mine, before)[0]] == ['training.serve.forward']


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """An empty store (as tests/test_store.py's)."""
    root = tmp_path / 'shared'
    monkeypatch.setenv(paths.SHARED_ENV, str(root))
    monkeypatch.setenv(store.TEAM_ENV, 'restored')
    monkeypatch.delenv(store.TEAM_ENV)
    monkeypatch.setattr(store, '_TEAMS', {})
    monkeypatch.setattr(store, '_VIEWS', {})
    store.init()
    yield root
    store.make_writable(root)


def test_eval_batch_refuses_a_flagged_teacher_and_reports_a_flagged_with(shared, capsys):
    """``eval-batch --teacher`` judges the group's run at the checkpoint named (``@itN``, ``@latest``, the final)
    before any checkpoint run is made; ``--with`` is played beside it, reported, never refused."""
    run = store.allocate_run('gen1-boss-aquamentus', 's1')
    _write_run(run.path, 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    assert eval_batch.teacher_checkpoint('gen1-boss-aquamentus/s1@it270') == \
        run.path / 'checkpoints' / 'it000270' / 'ckpt.pt'
    assert eval_batch.teacher_checkpoint('gen1-boss-aquamentus/s1@latest') == \
        run.path / 'checkpoints' / 'it000300' / 'ckpt.pt'
    groups = {GROUP: (GROUP,), 'ganon': ('ganon',)}
    args = SimpleNamespace(teacher=[f'{GROUP}=gen1-boss-aquamentus/s1'], with_=[], allow_unhealthy_teacher=[])
    with pytest.raises(eval_batch.BatchError, match='flagged at it300'):
        eval_batch.check_teacher_health(args, groups, 'd3first')
    args.allow_unhealthy_teacher = [GROUP]
    assert eval_batch.check_teacher_health(args, groups, 'd3first')[GROUP]['allowed']
    args = SimpleNamespace(teacher=[f'{GROUP}=gen1-boss-aquamentus/s1@it270'],
                           with_=['ganon=gen1-boss-aquamentus/s1'], allow_unhealthy_teacher=[])
    records = eval_batch.check_teacher_health(args, groups, 'd3first')
    assert records[GROUP]['state'] == 'healthy' and records['ganon']['state'] == 'flagged'
    assert 'eval-batch --with: teacher ganon: flagged' in capsys.readouterr().out


def test_judge_checkpoints_reports_each_checkpoints_health_and_measures_flagged_ones(tmp_path):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    plan = SimpleNamespace(pieces=[SimpleNamespace(iteration=it) for it in (240, 270, 300)],
                           parent=SimpleNamespace(path=run, identity='gen1-boss-aquamentus/s1'), group=GROUP,
                           route='d3first')
    found = judge.checkpoints_health(plan)
    assert found['last_healthy'] == 270
    assert [found['checkpoints'][it]['state'] for it in (240, 270, 300)] == ['healthy', 'healthy', 'flagged']


def test_the_cli_reports_the_checkpoints_and_exits_1_on_a_flagged_final(tmp_path, capsys):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    assert health.main([str(run), '--write']) == 1
    out = capsys.readouterr().out
    assert 'final it300 flagged; last healthy checkpoint: it270' in out and 'it300 (final): FLAGGED' in out
    assert (run / health.HEALTH_NAME).is_file()
    assert health.main([str(run), '--at', '270', '--json']) == 1
    assert json.loads(capsys.readouterr().out)['checkpoints']['270']['healthy'] is True


def test_a_run_whose_updates_roll_back_is_a_collapse_with_its_iterations_named(tmp_path, capsys):
    # 2.0.5.1 (gen5-ow-boulder/c1, every update rolled back): rooms that read healthy, but 11 of the 20 updates of
    # iterations 151-170 rolled back (0.55 > 0.5): a COLLAPSE from it170's checkpoints on, the span named; 10 of 20
    # (0.5, not above) is no collapse.
    rolled = set(range(151, 171, 2)) | {170}
    run = _write_run(tmp_path / 'run', 300, {'7:0x2a': _steady()}, CHECKPOINTS,
                     rollback=lambda it: it in rolled)
    judged = health.judge_run(run)
    assert judged['verdict'] == 'collapse' and judged['last_healthy'] == 150
    assert all(judged['checkpoints'][it]['healthy'] for it in (120, 150))
    for it in range(180, 301, 30):
        verdict = judged['checkpoints'][it]
        assert verdict['healthy'] is False and verdict['collapse'] == [[151, 170]]
        assert verdict['flags'][0]['metric'] == health.ROLLBACK and verdict['flags'][0]['value'] == 0.55
    text = health.flag_text(judged['checkpoints'][300]['flags'][0])
    assert text == 'COLLAPSE (never learning): losses/kl_rollback 0.55 > 0.5 of 20 consecutive iterations, it151-170'
    # every family's teacher is refused: the collapse is the run's, not a room's
    assert health.checkpoint_health(run / 'ckpt.pt', ['zol@d3first'])['state'] == 'flagged'
    with pytest.raises(health.Unhealthy, match='never learning'):
        health.check_teachers({FAMILY: str(run / 'ckpt.pt')})
    assert health.main([str(run)]) == 1
    out = capsys.readouterr().out
    assert 'final it300 collapse' in out and 'it300 (final): COLLAPSE' in out and 'it151-170' in out
    half = _write_run(tmp_path / 'half', 300, {'7:0x2a': _steady()}, CHECKPOINTS,
                      rollback=lambda it: it in set(range(151, 171, 2)))
    assert health.judge_run(half)['verdict'] == 'healthy'
    # a run whose every update rolls back, rooms never judged: a collapse from its first 20 iterations
    never = _write_run(tmp_path / 'never', 300, {'0:0x17': _steady(episodes=2, success=0.0)}, CHECKPOINTS,
                       rollback=lambda it: 1)
    judged = health.judge_run(never)
    assert judged['verdict'] == 'collapse' and judged['checkpoints'][300]['collapse'] == [[1, 300]]


def test_ten_rollbacks_in_a_row_are_frozen_with_the_first_iteration_and_the_checkpoint_before_named(tmp_path, capsys):
    # 2.0.6.0 (gen7-darknut-5x05/c1: 87 updates in a row rolled back from it514 to its end): healthy rooms, every
    # update from it205 on rolled back. FROZEN from the streak's tenth iteration (it214), so it210's checkpoint is
    # still healthy and every later one is flagged; the flag names it205 and it180, the last checkpoint before it.
    run = _write_run(tmp_path / 'run', 300, {'7:0x2a': _steady()}, CHECKPOINTS, rollback=lambda it: it >= 205)
    judged = health.judge_run(run)
    assert judged['verdict'] == 'collapse' and judged['last_healthy'] == 210
    assert 'frozen' not in judged['checkpoints'][210]
    for it, count in ((240, 36), (270, 66), (300, 96)):
        verdict = judged['checkpoints'][it]
        flag = verdict['flags'][0]
        assert verdict['healthy'] is False and verdict['frozen'] == [[205, it]]
        assert (flag['metric'], flag['value'], flag['limit']) == (health.FROZEN, count, 10)
        assert (flag['window'], flag['checkpoint'], flag['holds']) == ([205, it], 180, True)
    assert health.flag_text(judged['checkpoints'][240]['flags'][0]) == (
        "FROZEN (KL rollback): 36 updates in a row rolled back, it205-240 (10 or more): the weights are it204's; "
        "last checkpoint before it: it180")
    # the run's, not a room's: every family's teacher is refused
    assert health.checkpoint_health(run / 'ckpt.pt', ['zol@d3first'])['state'] == 'flagged'
    with pytest.raises(health.Unhealthy, match='FROZEN'):
        health.check_teachers({FAMILY: str(run / 'ckpt.pt')})
    assert health.main([str(run)]) == 1
    out = capsys.readouterr().out
    assert 'final it300 collapse' in out and 'it210: healthy' in out and 'it205-240 (10 or more)' in out


def test_nine_rollbacks_in_a_row_are_not_frozen_and_a_streak_that_ended_stays_named(tmp_path):
    nine = _write_run(tmp_path / 'nine', 300, {'7:0x2a': _steady()}, CHECKPOINTS,
                      rollback=lambda it: 205 <= it <= 213)
    assert health.judge_run(nine)['verdict'] == 'healthy'
    # ten, then the updates pass again (gen1-boss-aquamentus/s1's it666-675): no share COLLAPSE (10 of 20), FROZEN
    # at every checkpoint from it214 on, its streak no longer running; no numbered checkpoint before a streak from it5
    ten = _write_run(tmp_path / 'ten', 300, {'7:0x2a': _steady()}, CHECKPOINTS,
                     rollback=lambda it: 205 <= it <= 214 or 5 <= it <= 14)
    judged = health.judge_run(ten)
    early, late = judged['checkpoints'][300]['flags']
    assert judged['verdict'] == 'collapse' and 'collapse' not in judged['checkpoints'][300]
    assert judged['checkpoints'][300]['frozen'] == [[5, 14], [205, 214]]
    assert (early['checkpoint'], early['holds'], late['checkpoint'], late['holds']) == (None, False, 180, False)
    assert health.flag_text(early).endswith("the weights are it4's; no numbered checkpoint before it")
    assert judged['checkpoints'][180]['frozen'] == [[5, 14]] and 'frozen' not in health.judge(
        health.read_series(ten / 'metrics.jsonl'), [13])['checkpoints'][13]


def test_the_trailing_rollbacks_are_counted_over_the_rows_that_logged_them():
    columns = health.Columns()
    assert health.trailing_rollbacks(columns) == (0, None)
    for iteration, rolled in enumerate((1, 0, 1, None, 1, 1), 1):       # it4: a row without the key (imitation)
        columns.add(iteration, {} if rolled is None else {health.ROLLBACK_KEY: float(rolled)})
    assert health.trailing_rollbacks(columns) == (3, 3)
    columns.add(7, {health.ROLLBACK_KEY: 0.0})
    assert health.trailing_rollbacks(columns) == (0, None)


REAL_RUNS = Path.home() / 'triforce-shared' / 'runs'


@pytest.mark.skipif(not (REAL_RUNS / 'gen5-ow-boulder' / 'c1' / 'metrics.jsonl').is_file(), reason='no shared runs')
def test_the_real_never_learning_run_is_a_collapse_and_a_healthy_one_is_not():
    # gen5-ow-boulder/c1: 300 of 300 updates rolled back; gen5-ow-start/c1: 4 of 300 (1.3%).
    boulder = health.judge(health.read_series(REAL_RUNS / 'gen5-ow-boulder' / 'c1' / 'metrics.jsonl'), [300])
    assert boulder['checkpoints'][300]['collapse'] == [[1, 300]]
    start = health.judge(health.read_series(REAL_RUNS / 'gen5-ow-start' / 'c1' / 'metrics.jsonl'), [300])
    assert 'collapse' not in start['checkpoints'][300] and 'frozen' not in start['checkpoints'][300]
    assert boulder['checkpoints'][300]['frozen'] == [[1, 300]]


@pytest.mark.skipif(not (REAL_RUNS / 'gen7-darknut-5x05' / 'c1' / 'metrics.jsonl').is_file(), reason='no shared runs')
def test_the_real_frozen_run_is_flagged_from_its_tenth_rollback_and_names_the_checkpoint_before():
    # gen7-darknut-5x05/c1 (2.0.6.0, checkpoints every 100): it511-512 rolled back, then every update from it514 to
    # its end at it600. The trainer's stop would have come at it523, 77 iterations sooner.
    run = REAL_RUNS / 'gen7-darknut-5x05' / 'c1'
    series = health.read_series(run / 'metrics.jsonl')
    judged = health.judge(series, [500, 522, 523, 600], numbered=range(100, 601, 100))
    assert all('frozen' not in judged['checkpoints'][it] for it in (500, 522))
    assert judged['checkpoints'][523]['frozen'] == [[514, 523]]
    flag = judged['checkpoints'][600]['flags'][0]
    assert (flag['metric'], flag['value'], flag['window'], flag['checkpoint']) == (health.FROZEN, 87, [514, 600], 500)


def test_training_logs_the_aimless_frames_and_long_episodes_by_start_room():
    """``triforce.metrics``: an episode's ``aimless`` (its terminal info) by its start room, its count and the long
    ones (above ``LONG_AIMLESS_FRAMES``)."""
    rollout = metrics.RolloutMetrics()
    for frames, room in ((30, (1, 0x35, False)), (900, (1, 0x35, False)), (0, (7, 0x2a, False))):
        rollout.add_episode({'outcome': 'success', 'linger_room': list(room), 'entry': 'S',
                             'aimless': {'aimless_frames': frames, 'calm_frames': 200}})
    rollout.add_episode({'outcome': 'success', 'linger_room': [1, 0x35, False], 'entry': 'S',
                         'curriculum': {'index': 1, 'length': 4, 'point': 1}, 'aimless': {'aimless_frames': 999}})
    summary = rollout.summary()
    assert summary['aimless/room/1:0x35/frames'] == 465.0 and summary['aimless/room/7:0x2a/frames'] == 0.0
    assert (summary['aimless/room/1:0x35/episodes'], summary['aimless/room/1:0x35/long_episodes']) == (2.0, 1.0)
    assert summary['aimless/frames'] == 310.0       # room starts only: the curriculum's episode is left out


def test_training_logs_phase_starts_apart_and_the_stuck_tracks():
    """``triforce.metrics`` (2.0.4.0, T4): a phase start (``info['curriculum']['phase']``) counts as ``phase/*`` and
    the room's ``phase_*``, never as a curriculum start (``lab.health``'s curriculum flags read the backward tracks
    alone); a record that retired its track under the stuck rule counts in ``curriculum/stuck`` and the room's
    ``curriculum_stuck``; the family's episodes count the phase starts too."""
    rollout = metrics.RolloutMetrics()
    room = {'linger_room': [7, 0x0d, False], 'entry': 'W'}
    linger = {'max_steps': 5, 'max_frames': 40, 'tail_steps': 2, 'tail_frames': 10, 'steps': 50, 'frames': 900}
    for outcome in ('success', 'success', 'failure-hard'):
        rollout.add_episode({**room, 'outcome': outcome, 'blocks': 1, 'linger': linger,
                             'curriculum': {'track': 'd3first_7_0dw_0~phase-clear0', 'index': 0, 'length': 1,
                                            'point': 0, 'phase': 'clear'}})
    rollout.add_episode({**room, 'outcome': 'failure-hard',
                         'curriculum': {'track': 'd3first_7_0dw_0', 'index': 130, 'length': 211, 'point': 123,
                                        'stuck': True}})
    summary = rollout.summary()
    assert summary['phase/episodes'] == 3.0 and summary['phase/success_rate'] == pytest.approx(2 / 3)
    assert summary['room/7:0x0d/W/phase_episodes'] == 3.0
    assert summary['room/7:0x0d/W/phase_success_rate'] == pytest.approx(2 / 3)
    assert summary['curriculum/episodes'] == 1.0 and summary['room/7:0x0d/W/curriculum_episodes'] == 1.0
    assert summary['curriculum/stuck'] == 1.0 and summary['room/7:0x0d/W/curriculum_stuck'] == 1.0
    assert summary['episodes'] == 0.0
    assert not any(k.startswith(('curriculum/blocks', 'curriculum/linger', 'linger/', 'blocks')) for k in summary)
    assert health._FAMILY_EPISODES.match('family/wallmaster@d3first/phase/episodes')


def test_training_logs_the_time_from_a_bosss_kill_and_the_long_tails_by_start_room():
    """``triforce.metrics``: ``info['linger']``'s kill and heart container times by start room (the kill to the
    episode's end over the episodes with a kill, to the container over those that took it, the long ones), and the
    measured episodes and the long tails."""
    rollout = metrics.RolloutMetrics()
    linger = {'max_steps': 5, 'max_frames': 40, 'tail_steps': 2, 'tail_frames': 10, 'steps': 50, 'frames': 900}
    for kill, item, tail in ((300, 330, 10), (100, None, 700), (None, None, 10)):
        rollout.add_episode({'outcome': 'success', 'linger_room': [1, 0x35, False], 'entry': 'S',
                             'linger': {**linger, 'tail_frames': tail, 'boss_kill_frames': kill,
                                        'heart_container_frames': item}})
    summary = rollout.summary()
    assert summary['linger/room/1:0x35/kill_episodes'] == 2.0
    assert summary['linger/room/1:0x35/after_kill_frames'] == (600 + 800) / 2
    assert summary['linger/room/1:0x35/long_after_kill_episodes'] == 1.0
    assert summary['linger/room/1:0x35/kill_to_item_frames'] == 30.0
    assert (summary['linger/room/1:0x35/episodes'], summary['linger/room/1:0x35/long_tail_episodes']) == (3.0, 1.0)


def _write_curriculum_run(folder, iterations: int, families: dict, checkpoints=()):
    """A lab run of several families: each iteration ``families[family](iteration)`` gives its room starts
    (``episodes``, at 0.9 success in ``0:0x10/S``) and its curriculum starts in ``0:0x2f:cave/S`` (``curriculum``:
    (episodes, success rate, point / length) or None), exact numbers as ``triforce.metrics`` logs them."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for iteration in range(1, iterations + 1):
        line = {'iteration': iteration}
        for family, plan in families.items():
            numbers = plan(iteration)
            prefix = f'family/{family}/'
            line[prefix + 'room/0:0x10/S/episodes'] = float(numbers['episodes'])
            line[prefix + 'room/0:0x10/S/success_rate'] = 0.9
            line[prefix + 'episodes'] = float(numbers['episodes'])
            if numbers.get('curriculum'):
                episodes, success, point = numbers['curriculum']
                line[prefix + 'room/0:0x2f:cave/S/curriculum_episodes'] = float(episodes)
                line[prefix + 'room/0:0x2f:cave/S/curriculum_success_rate'] = success
                line[prefix + 'room/0:0x2f:cave/S/curriculum_point'] = point
                line[prefix + 'curriculum/episodes'] = float(episodes)
        lines.append(json.dumps(line))
    (folder / 'metrics.jsonl').write_text('\n'.join(lines) + '\n')
    (folder / 'ckpt.pt').write_bytes(b'final')
    for iteration in checkpoints:
        (folder / 'checkpoints' / f'it{iteration:06d}').mkdir(parents=True)
        (folder / 'checkpoints' / f'it{iteration:06d}' / 'ckpt.pt').write_bytes(b'numbered')
    return folder


def test_a_dead_curriculum_track_and_its_starved_family_are_flagged(tmp_path):
    """2.0.2.0's gen2-overworld/s2: a track at 0 success with its point stuck at 8 of 9, whose family's episodes stall
    to a few an iteration, is flagged by its success, its point and the family's episodes once the windows begin after
    the burn-in; a track that learns (success 0.7, its point moving every 20 iterations) and the busy families are
    not.  Before the windows fit (it150: the success window would begin at it51, before the first 30%) nothing new
    is judged."""
    run = _write_curriculum_run(tmp_path / 'run', 300, {
        'ow-start@d3first': lambda it: {'episodes': 2, 'curriculum': (3, 0.0, 8 / 9)},
        'ow-ghini@d3first': lambda it: {'episodes': 100, 'curriculum': (3, 0.7, max(1, 8 - it // 20) / 9)},
        'ow-leever@d3first': lambda it: {'episodes': 100},
    }, (150,))
    judged = health.judge_run(run)
    flags = {(f['family'], f['room'], f['metric']) for f in judged['checkpoints'][300]['flags']}
    assert flags == {('ow-start@d3first', '0:0x2f:cave/S', 'curriculum_success'),
                     ('ow-start@d3first', '0:0x2f:cave/S', 'curriculum_point'),
                     ('ow-start@d3first', health.FAMILY_WIDE, health.STARVED)}
    assert judged['verdict'] == 'flagged' and judged['last_healthy'] == 150
    assert not any(f['metric'] in (*health.CURRICULUM, health.STARVED) for f in judged['checkpoints'][150]['flags'])
    texts = [health.flag_text(f) for f in judged['checkpoints'][300]['flags']]
    assert 'ow-start@d3first 0:0x2f:cave/S curriculum_success 0.00 < 0.05, 300 curriculum episodes it201-300' in texts
    assert 'ow-start@d3first starved: 5.0 episodes an iteration < 15.0 (0.15 of the families\' median 100.0), ' \
           'it201-300' in texts
    closest = judged['checkpoints'][300]['closest']
    assert closest['curriculum_point']['family'] == 'ow-start@d3first'


def test_training_logs_the_curriculum_point_by_start_room():
    """``triforce.metrics``: a room's curriculum starts' mean point / track length (``lab.health``'s moving point)."""
    rollout = metrics.RolloutMetrics()
    for point in (8, 6):
        rollout.add_episode({'outcome': 'failure', 'linger_room': [0, 0x2f, True], 'entry': 'S',
                             'curriculum': {'track': 't', 'index': point, 'length': 9, 'point': point}})
    summary = rollout.summary()
    assert summary['room/0:0x2f:cave/S/curriculum_episodes'] == 2
    assert abs(summary['room/0:0x2f:cave/S/curriculum_point'] - 7 / 9) < 1e-12


# ------------------------------------------------------------------------------------------- probes (2.0.3.0)

def _endings(**counts) -> list[dict]:
    """Probe records as ``triforce.evaluate`` gives them: ``success`` and ``ending``, ``counts`` by ending."""
    return [{'success': ending == 'exit_correct', 'ending': ending.replace('_', '-')}
            for ending, count in counts.items() for _ in range(count)]


def test_aquamentus_s_teacher_is_probed_at_7x2a_with_1_heart_and_no_bomb():
    """The owner, Dec 4 (decisions "2.0.3.0's change document"): "the Aquamentus teacher's health includes Boss71's
    1-heart probe; low-heart starts only if it hides". The plan is Boss71's (`~/zelda/2.0.3.0-one-heart.md`): the
    walked seed state of 7x2a, every reset at 1 heart of its 9 containers with 0 bombs and no other hearts or bombs
    draw, 100 episodes to the chain's 2000 decisions; only the Aquamentus key has it."""
    from .conftest import REPO_STATES_DIR             # pylint: disable=import-outside-toplevel
    probe, = health.probes_for([FAMILY, 'zol@d3first'])
    assert health.probes_for(['zol@d3first', GROUP]) == []
    assert (probe.state, probe.hearts, probe.containers, probe.bombs, probe.episodes, probe.max_steps) == \
        ('d3first_7_2aw_0', 1.0, 9, 0, 100, 2000)
    config = health.probe_config(probe)
    spec = config.to_dict()['ram_randomization']
    assert config.name == GROUP and list(config.start_states) == ['d3first_7_2aw_0']
    assert spec['hp'] == [1 / 9, 1 / 9] and spec['bombs'] == [0, 0] and spec['bombs_share'] == 1.0
    assert not any(spec.get(key) for key in ('full_hp', 'chain_hp', 'chain_bombs', 'room_bombs', 'room_bomb_counts',
                                             'room_low_hearts'))
    assert config.max_steps == 2000 and config.to_dict().get('no_damage_steps') is None
    states = config.resolve_start_states(str(REPO_STATES_DIR))
    assert [p.rsplit('/', 1)[-1] for p in states] == ['d3first_7_2aw_0.state']


def test_the_probes_hearts_are_a_share_of_its_states_containers(game):
    """`hp` is a fraction of the state's heart containers: 1 heart is 1/9 only while the walked 7x2a state holds 9."""
    from .conftest import REPO_STATES_DIR             # pylint: disable=import-outside-toplevel
    for probe in health.PROBES:
        state = game.load(str(REPO_STATES_DIR / f'{probe.state}.state'), randomize_rng=False, fresh_room=False)
        assert state.max_health == probe.containers, probe


def test_a_probe_that_hides_is_reported_beside_the_measures_but_flags_nothing(tmp_path, monkeypatch, capsys):
    """An episode that ends neither won nor dead hides (Boss71: back through the door, `exit-wrong`, or pacing in the
    corner to the cap, `max-steps`); a checkpoint hides when more than 0.25 of them do. The result is played on the
    final and the last healthy checkpoint (`--probe`, a queue job; `lab.train` when a run ends), written into
    `health.json`, shown in the report and in every consumer's teacher line, kept by a later judgement without
    `--probe`; a checkpoint never probed says so. The verdict and the exit status stay the metrics' own."""
    from triforce import jobs                          # pylint: disable=import-outside-toplevel
    probe, = health.PROBES
    hiding = _endings(exit_wrong=61, max_steps=36, death=3)
    found = health.judge_probe(probe, hiding, 300, tmp_path / 'ckpt.pt')
    assert (found['won'], found['died'], found['hid'], found['hides']) == (0, 3, 97, True)
    assert found['endings'] == {'death': 3, 'exit-wrong': 61, 'max-steps': 36}
    fought = health.judge_probe(probe, _endings(exit_correct=70, death=25, max_steps=5), 300, tmp_path / 'ckpt.pt')
    assert (fought['won'], fought['died'], fought['hid'], fought['hides']) == (70, 25, 5, False)
    assert 'fights 5 of 100 (won 70, died 25; death 25, max-steps 5) <= 0.25 at it300' in health.probe_text(fought)

    run = _write_run(tmp_path / 'run', 300, {'7:0x2a': _steady()}, CHECKPOINTS)
    assert f'probe {FAMILY} 7x2a at 1 heart, no bomb: not run at it300' in health.report(health.judge_run(run))
    played = []

    def evaluate(probe_, checkpoint, iteration, parallel=8, states_dir=None, seed=0):
        del parallel, states_dir, seed
        played.append((probe_.key, iteration, str(checkpoint)))
        return health.judge_probe(probe_, hiding, iteration, checkpoint)

    monkeypatch.setattr(health, 'run_probe', evaluate)
    monkeypatch.setattr(jobs, 'require_job', lambda: None)
    assert health.main([str(run), '--probe', '--write']) == 0          # healthy: the probe flags nothing
    out = capsys.readouterr().out
    assert 'final it300 healthy' in out
    assert f'probe {FAMILY} 7x2a at 1 heart, no bomb: HIDES 97 of 100 (won 0, died 3; death 3, exit-wrong 61, ' \
           'max-steps 36) > 0.25 at it300' in out
    assert played == [(FAMILY, 300, str(run / 'ckpt.pt'))]
    record = health.run_health(run, None, [FAMILY])
    assert record['state'] == 'healthy' and record['source'] == health.HEALTH_NAME
    assert record['probes'] == [health.probe_text(found)]
    assert 'HIDES 97 of 100' in health.teacher_line(FAMILY, record)
    assert health.main([str(run), '--write']) == 0                      # judged again: the probe is kept
    assert health.read_health(run)['probes'][0]['hides'] is True
    assert health.run_health(run, 270, [FAMILY])['probes'] == [
        f'probe {FAMILY} 7x2a at 1 heart, no bomb: not run at it270 (python -m triforce.lab.health RUN --probe)']
    # a sealed run's health.json of other settings (written before a recalibration, as every run's from before FROZEN):
    # the run is judged again from its metrics, and the probe it played keeps its result
    written = health.read_health(run)
    health.write_health(run, {**written, 'settings': {**written['settings'], 'schema': health.SCHEMA - 1}})
    record = health.run_health(run, None, [FAMILY])
    assert record['source'] == f'metrics.jsonl ({health.HEALTH_NAME} of other settings)'
    assert record['probes'] == [health.probe_text(found)]
    health.write_health(run, written)

    # A flagged final: the probe is played on it and on the last healthy checkpoint, the one a teacher is then taken
    # from; lab.train does the same when a run ends.
    collapsed = _write_run(tmp_path / 'collapsed', 300, {'7:0x2a': _collapsing(281)}, CHECKPOINTS)
    played.clear()
    judged = train.write_run_health(collapsed, parallel=4)
    assert judged['verdict'] == 'flagged' and judged['last_healthy'] == 270
    assert [(key, it) for key, it, _ in played] == [(FAMILY, 270), (FAMILY, 300)]
    assert played[0][2] == str(collapsed / 'checkpoints' / 'it000270' / 'ckpt.pt')
    assert [p['iteration'] for p in health.read_health(collapsed)['probes']] == [270, 300]
    assert health.run_health(collapsed, 270, [FAMILY])['probes'][0].startswith(f'probe {FAMILY} 7x2a at 1 heart')

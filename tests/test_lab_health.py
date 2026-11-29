"""A teacher's health by checkpoint (``triforce.lab.health``, docs/lab.md "A teacher's health"): on synthetic training
metrics a late collapse is flagged and the last healthy checkpoint named, a dip that recovers flags only the
checkpoints inside it, binomial noise alone flags nothing; the gate refuses a flagged teacher unless its key is
allowed, judging only the keys it serves; training logs the aimless frames by start room."""

import argparse
import json

import numpy as np
import pytest

from triforce import metrics
from triforce.lab import health, train

FAMILY = 'boss-test@d3first'


def _write_run(folder, iterations: int, rooms: dict, checkpoints=(), seed: int = 0, waste=None):
    """A lab run's ``metrics.jsonl`` (``family/<FAMILY>/...`` numbers as ``triforce.metrics`` logs them) and numbered
    checkpoints.  ``rooms``: room -> f(iteration) giving (episodes, success rate, tail frames, aimless frames or None
    [, frames after a boss's kill, every episode a kill]); ``waste``: f(iteration) giving the family's
    ``waste_frames_per_episode``."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for iteration in range(1, iterations + 1):
        line = {'iteration': iteration, 'steps': iteration * 4096}
        total = 0
        for room, plan in rooms.items():
            episodes, rate, tail, aimless, *after_kill = plan(iteration)
            episodes = int(rng.poisson(episodes))
            if not episodes:
                continue
            total += episodes
            successes = int(rng.binomial(episodes, rate))
            prefix = f'family/{FAMILY}/'
            line[f'{prefix}room/{room}/S/episodes'] = float(episodes)
            line[f'{prefix}room/{room}/S/success_rate'] = successes / episodes
            line[f'{prefix}linger/room/{room}/tail_frames'] = float(tail)
            if aimless is not None:
                line[f'{prefix}aimless/room/{room}/frames'] = float(aimless)
            if after_kill:
                line[f'{prefix}linger/room/{room}/kill_episodes'] = float(episodes)
                line[f'{prefix}linger/room/{room}/after_kill_frames'] = float(after_kill[0])
        line[f'family/{FAMILY}/episodes'] = float(total)
        if waste is not None:
            line[f'family/{FAMILY}/waste_frames_per_episode'] = float(waste(iteration))
        lines.append(json.dumps(line))
    (folder / 'metrics.jsonl').write_text('\n'.join(lines) + '\n')
    (folder / 'ckpt.pt').write_bytes(b'final')
    for iteration in checkpoints:
        numbered = folder / 'checkpoints' / f'it{iteration:06d}'
        numbered.mkdir(parents=True)
        (numbered / 'ckpt.pt').write_bytes(b'numbered')
    return folder


def _steady(episodes=20, rate=0.9, tail=20, aimless=5):
    return lambda iteration: (episodes, rate, tail, aimless)


def _collapsing(start: int, end: int = 10 ** 9, episodes=20):
    """A boss room: 0.9 success and a short tail, then from ``start`` to ``end`` Link wanders after the kill."""
    def plan(iteration):
        if start <= iteration <= end:
            return episodes // 2, 0.2, 1500, 900, 1800
        return episodes, 0.9, 20, 5, 60
    return plan


CHECKPOINTS = tuple(range(30, 301, 30))


def test_a_late_collapse_is_flagged_and_the_last_healthy_checkpoint_named(tmp_path):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281), '7:0x2a': _steady()}, CHECKPOINTS)
    judged = health.judge_run(run)
    assert judged['final'] == 300 and judged['verdict'] == 'flagged'
    flags = judged['checkpoints'][300]['flags']
    assert {f['metric'] for f in flags} == {'success', 'tail', 'aimless', 'after_kill'}
    assert {f['room'] for f in flags} == {'1:0x35'}            # the other room stayed healthy
    assert judged['last_healthy'] == 270
    assert all(judged['checkpoints'][it]['healthy'] for it in (120, 150, 180, 210, 240, 270))
    # health.json round-trips, and a checkpoint is judged where its run's metrics are
    health.write_health(run, judged)
    assert health.read_health(run)['checkpoints'][270]['healthy']
    final = health.checkpoint_health(run / 'ckpt.pt')
    assert (final['state'], final['iteration'], final['last_healthy'], final['source']) == \
           ('flagged', 300, 270, health.HEALTH_NAME)
    assert health.checkpoint_health(run / 'checkpoints' / 'it000270' / 'ckpt.pt')['state'] == 'healthy'


def test_a_dip_that_recovers_flags_only_the_checkpoints_inside_it(tmp_path):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(225, 250), '7:0x2a': _steady()}, CHECKPOINTS)
    judged = health.judge_run(run)
    assert judged['verdict'] == 'healthy' and judged['last_healthy'] == 300
    assert not judged['checkpoints'][240]['healthy']
    assert judged['checkpoints'][270]['healthy'] and judged['checkpoints'][210]['healthy']


def test_binomial_noise_alone_flags_nothing_after_the_first_30_percent(tmp_path):
    """A sparse room (3 episodes an iteration at 50%) beside a busy one: the windows hold 90 episodes at most."""
    for seed in range(5):
        run = _write_run(tmp_path / f'run{seed}', 600, {'6:0x3a': _steady(3, 0.5, 60, 10), '9:0x17': _steady()},
                         range(60, 601, 60), seed=seed)
        judged = health.judge_run(run)
        assert all(judged['checkpoints'][it]['healthy'] for it in range(240, 601, 60)), seed


def test_a_window_holds_the_episodes_nearest_the_checkpoint():
    """The shortest run of iterations holding ``episodes``, at most ``window``: a busy room's window is a few
    iterations, a sparse room's the whole 30."""
    subject = health.Subject(FAMILY, '1:0x35', np.array([10.0] * 50), {'success': np.full(50, 9.0)},
                             {'success': np.full(50, 10.0)})
    found = health.windows(subject, window=30, episodes=100)
    assert (found.start[49], found.episodes[49]) == (40, 100.0)
    sparse = health.windows(subject, window=30, episodes=1000)
    assert (sparse.start[49], sparse.episodes[49]) == (20, 300.0)
    assert found.values['success'][49] == pytest.approx(0.9)


def test_a_run_before_the_per_room_aimless_frames_is_judged_on_its_familys_waste(tmp_path):
    """gen1's runs log the rows' waste a family (``waste_frames_per_episode``), not the aimless frames by room: the
    Aquamentus teacher's rose from ~12 to ~1,460 frames after its collapse."""
    rooms = {'1:0x35': lambda it: (20, 0.9, 20, None)}
    run = _write_run(tmp_path / 'run', 300, rooms, CHECKPOINTS, waste=lambda it: 1400 if it > 285 else 12)
    judged = health.judge_run(run)
    flag, = judged['checkpoints'][300]['flags']
    assert (flag['room'], flag['metric']) == (health.FAMILY_WIDE, 'aimless')
    assert judged['last_healthy'] == 270


def test_the_gate_refuses_a_flagged_teacher_unless_its_key_is_allowed(tmp_path):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    teachers = {FAMILY: str(run / 'ckpt.pt')}
    with pytest.raises(health.Unhealthy, match=r'boss-test@d3first: .* at iteration 300 .*last healthy checkpoint: '
                                               r'it270'):
        health.check_teachers(teachers)
    record = health.check_teachers(teachers, allowed=[FAMILY])[FAMILY]
    assert (record['state'], record['allowed']) == ('flagged', True)
    # a numbered checkpoint before the collapse passes; a teacher used for another family's key is judged on it
    healthy = health.check_teachers({FAMILY: str(run / 'checkpoints' / 'it000270' / 'ckpt.pt')})[FAMILY]
    assert (healthy['state'], healthy['iteration']) == ('healthy', 270)
    with pytest.raises(health.Unhealthy, match='no teacher of that name'):
        health.check_allowed(['zol@d3first'], [FAMILY])
    # a run without metrics is unjudged, never refused
    bare = tmp_path / 'bare'
    bare.mkdir()
    (bare / 'ckpt.pt').write_bytes(b'x')
    assert health.check_teachers({'zol': str(bare / 'ckpt.pt')})['zol']['state'] == 'unjudged'


def test_a_group_teacher_is_judged_on_the_keys_it_serves(tmp_path):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    other = health.checkpoint_health(run / 'ckpt.pt', ['zol@d3first'])
    assert other['state'] == 'flagged'      # no family of that name in the run: every family counts
    lines = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    for line in lines:      # a second family in the run, healthy
        line.update({'family/zol@d3first/room/0:0x77/S/episodes': 20.0,
                     'family/zol@d3first/room/0:0x77/S/success_rate': 0.95,
                     'family/zol@d3first/linger/room/0:0x77/tail_frames': 10.0})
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


def test_lab_train_refuses_a_flagged_teacher_and_records_an_allowed_one(tmp_path):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    args = argparse.Namespace(allow_unhealthy_teacher=[], rehearse=None)
    with pytest.raises(train.Refused, match='--allow-unhealthy-teacher boss-test@d3first'):
        train.judge_teachers(args, {FAMILY: str(run / 'ckpt.pt')}, None)
    args.allow_unhealthy_teacher = [FAMILY]
    teachers, rehearse = train.judge_teachers(args, {FAMILY: str(run / 'ckpt.pt')}, None)
    assert teachers[FAMILY]['allowed'] and teachers[FAMILY]['state'] == 'flagged' and rehearse is None
    # a rehearsed cache whose recorded teacher collapsed is refused the same way
    cache = tmp_path / 'cache'
    cache.mkdir()
    (cache / 'cache.json').write_text(json.dumps({'keys': [FAMILY, 'zol@d3first'], 'recorded': [
        {'key': FAMILY, 'source': 'resets', 'teacher': str(run)},
        {'key': 'zol@d3first', 'source': 'resets', 'teacher': None}]}))
    args = argparse.Namespace(allow_unhealthy_teacher=[], rehearse=str(cache))
    with pytest.raises(train.Refused, match='--rehearse'):
        train.judge_teachers(args, None, [FAMILY, 'zol@d3first'])
    _, rehearse = train.judge_teachers(args, None, ['zol@d3first'])
    assert rehearse['zol@d3first']['state'] == 'unjudged'


def test_the_cli_reports_the_checkpoints_and_exits_1_on_a_flagged_final(tmp_path, capsys):
    run = _write_run(tmp_path / 'run', 300, {'1:0x35': _collapsing(281)}, CHECKPOINTS)
    assert health.main([str(run), '--write']) == 1
    out = capsys.readouterr().out
    assert 'final it300 flagged; last healthy checkpoint: it270' in out and 'it300 (final): FLAGGED' in out
    assert (run / health.HEALTH_NAME).is_file()
    assert health.main([str(run), '--at', '270', '--json']) == 1
    assert json.loads(capsys.readouterr().out)['checkpoints']['270']['healthy'] is True


def test_training_logs_the_aimless_frames_by_start_room():
    """``triforce.metrics``: an episode's ``aimless`` (its terminal info) by its start room, as linger's."""
    rollout = metrics.RolloutMetrics()
    for frames, room in ((30, (1, 0x35, False)), (90, (1, 0x35, False)), (0, (7, 0x2a, False))):
        rollout.add_episode({'outcome': 'success', 'linger_room': list(room), 'entry': 'S',
                             'aimless': {'aimless_frames': frames, 'calm_frames': 200}})
    rollout.add_episode({'outcome': 'success', 'linger_room': [1, 0x35, False], 'entry': 'S',
                         'curriculum': {'index': 1, 'length': 4, 'point': 1}, 'aimless': {'aimless_frames': 999}})
    summary = rollout.summary()
    assert summary['aimless/room/1:0x35/frames'] == 60.0 and summary['aimless/room/7:0x2a/frames'] == 0.0
    assert summary['aimless/frames'] == 40.0       # room starts only: the curriculum's episode is left out


def test_training_logs_the_time_from_a_bosss_kill_by_start_room():
    """``triforce.metrics``: ``info['linger']``'s kill and heart container times by start room: the kill to the
    episode's end over the episodes with a kill, to the container over those that took it."""
    rollout = metrics.RolloutMetrics()
    linger = {'max_steps': 5, 'max_frames': 40, 'tail_steps': 2, 'tail_frames': 10, 'steps': 50, 'frames': 900}
    for kill, item in ((300, 330), (500, None), (None, None)):
        rollout.add_episode({'outcome': 'success', 'linger_room': [1, 0x35, False], 'entry': 'S',
                             'linger': {**linger, 'boss_kill_frames': kill, 'heart_container_frames': item}})
    summary = rollout.summary()
    assert summary['linger/room/1:0x35/kill_episodes'] == 2.0
    assert summary['linger/room/1:0x35/after_kill_frames'] == (600 + 400) / 2
    assert summary['linger/room/1:0x35/kill_to_item_frames'] == 30.0

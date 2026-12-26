"""A training's health as it trains (``triforce.lab.watch``, docs/lab.md "A training's health as it trains"): on
metrics cut from recorded runs, a room never learned (``gen4-wizzrobe/s2``'s 9x10 S) and the late collapses of gen1's
Aquamentus and Ganon are flagged at the first checkpoint the data allows, and a healthy run's slow room
(``gen4-boss-gleeok/s1``'s 4x13 W) is not; the probe's rule on the recorded act-mode reads flags overworld s2's
``start`` and Gohma's it720 and passes the healthy runs; the metrics are read as columns as ``read_series`` reads
them; training logs a start room's endings; the trainer's check prints its line, reports it to the job and writes
``health.json``; ``triforce job wait`` says a new ``HEALTH:`` line."""

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from triforce import jobqueue as q
from triforce import job, jobs, metrics
from triforce.lab import health, watch

FIXTURES = Path(__file__).parent / 'fixtures' / 'watch'


def _series(name: str) -> health.Series:
    """A fixture's metrics (cut from a recorded run's ``metrics.jsonl``: its families' rooms of interest)."""
    columns = health.Columns()
    with gzip.open(FIXTURES / f'{name}.jsonl.gz', 'rt', encoding='utf-8') as file:
        for line in file:
            record = json.loads(line)
            columns.add(record['iteration'], record)
    return health.series_of(columns)


def _flags(series: health.Series, checkpoints, planned=None) -> dict:
    """Each checkpoint's watch flags as (kind, room) pairs."""
    judged = health.judge(series, checkpoints, planned=planned)
    found = watch.judge_metrics(series, checkpoints, judged, planned)
    return {it: sorted({(f['kind'], f['room']) for f in v['flags']}) for it, v in found.items()}


def test_a_room_never_learned_is_flagged_at_the_first_checkpoint_past_300_iterations():
    """gen4-wizzrobe/s2 (1831 iterations, a checkpoint every 114): 9x10 S walked back out of the door it came in from
    its first iteration (success 0.00-0.02 to it1831); its tracks ended near it300, and it456 is the first checkpoint
    whose 100 iterations hold no curriculum success.  9x30 E learned slowly (0.02-0.14 to it360) and is not flagged."""
    flags = _flags(_series('wizzrobe-s2'), (114, 228, 342, 456), planned=1831)
    assert flags[114] == flags[228] == flags[342] == []
    assert flags[456] == [(watch.NEVER, '9:0x10/S')]


def test_the_never_learned_line_names_the_window_and_the_best_so_far():
    series = _series('wizzrobe-s2')
    judged = health.judge(series, [456], planned=1831)
    flag = watch.judge_metrics(series, [456], judged, 1831)[456]['flags'][0]
    assert flag['window'] == [357, 456] and flag['curriculum_episodes'] == 0 and flag['best'] < watch.NEVER_BEST
    assert flag['text'].startswith('NEVER-LEARNED wizzrobe@d3first 9:0x10/S: success 0.002 (upper 0.007) of 1762')


def test_the_gen1_late_collapses_are_flagged_at_their_first_checkpoint_after_them():
    """gen1-boss-aquamentus/s1r collapsed in 1x35 from it678 (healthy at it675), gen1-ganon/s1r in 9x42 in its last
    12 iterations (healthy at it720); a checkpoint every 45 (and the final, it733)."""
    checkpoints = (*range(45, 733, 45), 733)
    aquamentus = _flags(_series('aquamentus-s1r'), checkpoints)
    assert [it for it, found in aquamentus.items() if found] == [720, 733]
    assert (watch.COLLAPSE, '1:0x35/S') in aquamentus[720]
    ganon = _flags(_series('ganon-s1r'), checkpoints)
    assert [it for it, found in ganon.items() if found] == [733]
    assert (watch.COLLAPSE, '9:0x42/S') in ganon[733]


def test_a_healthy_runs_slow_room_is_not_flagged_while_its_tracks_still_win():
    """gen4-boss-gleeok/s1 (4733 iterations, a checkpoint every 296): 4x13 W's room starts won under 0.05 until about
    it600 while its tracks won 0.13-0.20; nothing is flagged."""
    flags = _flags(_series('gleeok-s1'), range(296, 1500, 296), planned=4733)
    assert all(found == [] for found in flags.values())


def _probes(name: str) -> dict:
    """The recorded seed-2000 reads of a run's checkpoints (gen48's ``target/s1run/reads``) as probe results, cut to
    the probe's episodes a state."""
    found = json.loads((FIXTURES / 'probe-reads.json').read_text(encoding='utf-8'))[name]
    return {int(it): result for it, result in found.items()}


def _flagged(name: str) -> dict:
    return {it: [f['room'] for f in v['flags']] for it, v in watch.judge_probes(_probes(name)).items() if v['flags']}


def test_the_probe_flags_the_act_mode_collapses_the_training_metrics_never_show():
    """Overworld s2's power-on ``start``: read 92, 100, 39, 33, 30 at it1368-1824 (30 a state here, of its 102); Gohma
    (one state, 100): 100 to it540, 89 at it585, 100 at it630 and it675, 88 at it720.  Both trained at 0.97-1.00."""
    assert _flagged('overworld-s2') == {1596: ['start'], 1710: ['start'], 1824: ['start']}
    assert _flagged('gohma-s1') == {585: ['d3first_6_1cs_0'], 720: ['d3first_6_1cs_0']}


def test_the_probe_passes_the_healthy_runs_reads():
    assert _flagged('rooms-s2') == {} and _flagged('gleeok-s1') == {}
    first = watch.judge_probes(_probes('gleeok-s1'))
    assert first[min(first)]['state'] == 'first' and first[max(first)]['state'] == 'healthy'


def test_a_probes_episodes_spread_a_budget_over_the_runs_states():
    assert watch.probe_episodes(1) == watch.PROBE_MAX
    assert watch.probe_episodes(15) == 67
    assert watch.probe_episodes(102) == watch.PROBE_MIN


def test_the_columns_read_a_file_as_the_training_logs_it_and_wait_for_a_line_being_written(tmp_path):
    """``health.Columns``: ``add`` takes the metrics as logged (numpy numbers; nothing for None or a non-finite one),
    ``read`` the complete lines past what it read; both give ``read_series``'s series."""
    rows = [{'iteration': it, 'family/k/room/1:0x35/S/episodes': np.float64(10.0),
             'family/k/room/1:0x35/S/success_rate': 0.5 if it < 3 else math.nan,
             'family/k/room/1:0x35/S/ending/exit-wrong': 0.5, 'family/k/episodes': np.int64(10), 'other': None}
            for it in range(1, 5)]
    logged = [{k: float(v) for k, v in row.items() if v is not None and math.isfinite(float(v))} for row in rows]
    path = tmp_path / 'metrics.jsonl'
    text = ''.join(json.dumps(row) + '\n' for row in logged)
    path.write_text(text[:-5])                      # the last line still being written
    columns = health.Columns()
    assert columns.read(path) == 3
    path.write_text(text)
    assert columns.read(path) == 1
    live = health.Columns()
    for row in rows:
        live.add(row['iteration'], row)
    for found in (health.series_of(columns), health.series_of(live), health.read_series(path)):
        (entry,) = found.entries
        assert (entry.family, entry.room) == ('k', '1:0x35/S')
        assert list(entry.successes) == [5.0, 5.0, 0.0, 0.0]
        assert list(entry.endings['exit-wrong']) == [5.0] * 4
        assert list(found.families['k']) == [10.0] * 4


def test_training_logs_a_start_rooms_endings():
    rollout = metrics.RolloutMetrics()
    for ending in ('exit-wrong', 'exit-wrong', 'exit-correct', 'death'):
        rollout.add_episode({'outcome': 'success' if ending == 'exit-correct' else 'hard-failure', 'ending': ending,
                             'linger_room': [9, 0x10, False], 'entry': 'S'})
    summary = rollout.summary()
    assert summary['room/9:0x10/S/ending/exit-wrong'] == 0.5
    assert summary['room/9:0x10/S/ending/death'] == summary['room/9:0x10/S/ending/exit-correct'] == 0.25


def _run(tmp_path, name: str, checkpoints, planned: int) -> Path:
    """A run folder of a fixture: its metrics, numbered checkpoints and ``run.json``'s planned iterations."""
    run = tmp_path / name
    run.mkdir()
    with gzip.open(FIXTURES / f'{name}.jsonl.gz', 'rt', encoding='utf-8') as file:
        (run / 'metrics.jsonl').write_text(file.read())
    for it in checkpoints:
        (run / 'checkpoints' / f'it{it:06d}').mkdir(parents=True)
        (run / 'checkpoints' / f'it{it:06d}' / 'ckpt.pt').write_bytes(b'')
    (run / 'run.json').write_text(json.dumps({'args': {'iterations': planned}, 'families': ['wizzrobe@d3first']}))
    return run


def test_the_trainers_check_prints_its_line_reports_it_and_writes_health_json(tmp_path, monkeypatch):
    """``Watcher``: a resumed run's metrics read once, each logged iteration added; at a checkpoint the ``HEALTH:``
    line, the job's report and ``health.json`` (``lab.health``'s verdicts and the watch's), judged against the
    planned length while the run trains."""
    run = _run(tmp_path, 'wizzrobe-s2', (114, 228, 342, 456), 1831)
    lines, reports = [], []
    monkeypatch.setattr(jobs, 'report_health', reports.append)
    watcher = watch.Watcher(run, log=lines.append)
    assert len(watcher.columns) == 460
    watcher.checkpoint(456)
    assert lines[-1].startswith('HEALTH: ') and 'it456: FLAGGED: NEVER-LEARNED wizzrobe@d3first 9:0x10/S' in lines[-1]
    assert lines[-1].endswith(f"probe due: python -m triforce.lab.watch --probe {run}@it456")
    assert reports[-1]['state'] == 'flagged' and reports[-1]['iteration'] == 456
    written = health.read_health(run)
    assert written['planned'] == 1831 and written['checkpoints'][456]['healthy'] is None     # its first 30%
    assert written['watch']['checkpoints']['456']['state'] == 'flagged'
    assert health.run_health(run, 456)['source'] == health.HEALTH_NAME


def test_a_run_still_training_is_judged_against_its_planned_length(tmp_path):
    run = _run(tmp_path, 'wizzrobe-s2', (456,), 1831)
    assert health.planned_iterations(run) == 1831
    assert health.judge_run(run)['checkpoints'][456]['healthy'] is None         # its first 30% of 1831
    (run / 'train_summary.json').write_text(json.dumps({'iterations': 460}))
    assert health.planned_iterations(run) is None
    assert health.judge_run(run)['checkpoints'][456]['healthy'] is not None     # 30% of its 460 rows


def test_a_failing_check_is_printed_and_the_training_goes_on(tmp_path, monkeypatch):
    run = _run(tmp_path, 'wizzrobe-s2', (456,), 1831)
    lines = []
    watcher = watch.Watcher(run, log=lines.append)
    monkeypatch.setattr(watch, 'watch_run', lambda *a, **k: 1 / 0)
    assert watcher.checkpoint(456) is None
    assert 'not judged (ZeroDivisionError' in lines[-1] and 'the training goes on' in lines[-1]


def test_the_watcher_says_frozen_from_the_tenth_rollback_in_a_row_and_judges_the_run_once(tmp_path, monkeypatch):
    """``Watcher.frozen`` (``lab.train`` asks it after every iteration): nothing for nine updates in a row rolled
    back; at the tenth the flag's text, with the run judged as at a checkpoint (its ``HEALTH:`` line with the flag
    first, the job's report, ``health.json``); while the streak runs on the text again and no second line; None once
    an update passes."""
    run = _run(tmp_path, 'wizzrobe-s2', (342, 456), 1831)
    lines, reports = [], []
    monkeypatch.setattr(jobs, 'report_health', reports.append)
    watcher = watch.Watcher(run, log=lines.append)
    for iteration in range(461, 470):
        watcher.add(iteration, {health.ROLLBACK_KEY: 1.0})
        assert watcher.frozen(iteration) is None
    assert not lines and not reports
    watcher.add(470, {health.ROLLBACK_KEY: 1.0})
    assert watcher.frozen(470) == ("FROZEN (KL rollback): 10 updates in a row rolled back, it461-470 (10 or more): "
                                   "the weights are it460's; last checkpoint before it: it456")
    assert len(lines) == 1 and lines[0].startswith('HEALTH: ')
    assert 'it470: FLAGGED: lab.health FROZEN (KL rollback): 10 updates in a row rolled back, it461-470' in lines[0]
    assert (reports[-1]['state'], reports[-1]['iteration']) == ('flagged', 470)
    assert health.read_health(run)['checkpoints'][470]['frozen'] == [[461, 470]]
    watcher.add(471, {health.ROLLBACK_KEY: 1.0})
    assert '11 updates in a row rolled back, it461-471' in watcher.frozen(471) and len(lines) == 1
    watcher.add(472, {health.ROLLBACK_KEY: 0.0})
    assert watcher.frozen(472) is None
    # a checkpoint's own check just judged the iteration: no second line for it
    for iteration in range(473, 483):
        watcher.add(iteration, {health.ROLLBACK_KEY: 1.0})
    assert watcher.frozen(482, judged=True).startswith('FROZEN (KL rollback): 10 updates') and len(lines) == 1


def test_the_command_reads_a_run_and_a_trial_probe(tmp_path, capsys):
    run = _run(tmp_path, 'wizzrobe-s2', (342, 456), 1831)
    trial = tmp_path / 'trial'
    for it, won in ((342, 30), (456, 9)):
        watch.file_probe(run, {'iteration': it, 'episodes_per_state': 30,
                               'families': {'wizzrobe@d3first': {'d3first_9_10s_0': {'n': 30, 'successes': won}}}},
                         trial)
    assert watch.main([str(run), '--probes-dir', str(trial)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert 'it342: healthy' in out[0] and 'probe it342: first (1 states x 30)' in out[0]
    assert 'it456: FLAGGED: NEVER-LEARNED' in out[1]
    assert 'PROBE-COLLAPSE wizzrobe@d3first d3first_9_10s_0: 9/30' in out[1]


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(tmp_path / 'queue'))
    con = q.connect(tmp_path / 'queue')
    yield con
    con.close()


def test_the_job_wait_says_a_new_health_line_at_once(queue, monkeypatch):
    """``jobs.report_health`` writes the job's ``health``; ``triforce job wait`` says its line at the first look and
    again only when it changes, and ``list``'s lines carry it."""
    job_id = queue.execute("INSERT INTO jobs (agent, task, name, kind, status, priority) VALUES ('a', 't', 'n', "
                           "'train', 'running', 2)").lastrowid
    monkeypatch.setenv(jobs.JOB_ID_ENV, str(job_id))
    monkeypatch.setattr(q, 'unit_job', lambda unit: job_id)
    seen: dict = {}
    assert job.health_news(['unit'], seen) == []
    jobs.report_health({'iteration': 114, 'state': 'healthy', 'line': 'HEALTH: r it114: healthy'})
    assert job.health_news(['unit'], seen) == [f'#{job_id} HEALTH: r it114: healthy']
    assert job.health_news(['unit'], seen) == []
    jobs.report_health({'iteration': 228, 'state': 'flagged', 'line': 'HEALTH: r it228: FLAGGED: ...'})
    assert job.health_news(['unit'], seen) == [f'#{job_id} HEALTH: r it228: FLAGGED: ...']
    (row,) = q.read_jobs(queue, 'id = ?', (job_id,))
    assert job.health_line(row) == 'HEALTH: r it228: FLAGGED: ...'

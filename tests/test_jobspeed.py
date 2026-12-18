"""A training's steps a second on record (``triforce.jobspeed``, round40.md "Steps a second on record"): the report a
training writes (``jobs.Speed``), the wrapper's samples, the normal (Dec 18: the median of 3 ended trainings of the
same shape at a similar load, the line between two load bands' medians, else none), the SLOW mark (more than a
quarter below its normal for more than ten minutes, with since when and what ran beside it), the last line of a
training (IN or OUT OF BOUNDS), a job that reports a training's speed made one, ``triforce job speed`` and the
backfill from a run folder; one real wrapper run end to end."""

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from triforce import jobqueue as q
from triforce import jobs, jobspeed

SHAPE = jobspeed.shape('hitnet-768 eager', 20, '4:0.25')
T0 = 1_800_000_000.0


@pytest.fixture
def con(tmp_path, monkeypatch):
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(tmp_path))
    (tmp_path / 'loadavg').write_text('12.50 11.00 10.00 3/900 1\n')
    monkeypatch.setenv(q.LOADAVG_ENV, str(tmp_path / 'loadavg'))
    connection = q.connect(tmp_path)
    yield connection
    connection.close()


def add_job(con, name: str, start: float, end=None, kind='train', games=20, shape=SHAPE, status=None) -> int:
    """A job row; a training with a speed report of ``shape``."""
    speed = None if kind != 'train' else json.dumps({'steps': 0, 'games': games, 'shape': shape, 'mean': None})
    cursor = con.execute(
        "INSERT INTO jobs (agent, task, subtask, name, kind, status, admitted_ts, finished_ts, speed) "
        "VALUES ('a', 't', ?, ?, ?, ?, ?, ?, ?)",
        (name, name, kind, status or ('running' if end is None else 'completed'), start, end, speed))
    return cursor.lastrowid


LOAD = 12.5         # the fixture's load average: the samples' load unless a test says another


def add_samples(con, job_id: int, start: float, rates: list[float], step: float = 120.0, steps: float = 0.0,
                load=LOAD):
    """Samples every ``step`` seconds from ``start``, the steps growing at each rate in turn, each at ``load`` (one
    number, or one a rate)."""
    loads = load if isinstance(load, list) else [load] * len(rates)
    jobspeed.sample(con, job_id, start, {'steps': steps}, live=False)
    for index, (rate, at) in enumerate(zip(rates, loads), 1):
        steps += rate * step
        jobspeed.sample(con, job_id, start + index * step, {'steps': steps, 'sps': rate, 'mean': rate}, live=False)
        con.execute("UPDATE speed_samples SET load = ? WHERE job = ? AND ts = ?", (at, job_id, start + index * step))


RUN_SLOTS = itertools.count()     # each ended run of a test at its own time (none overlaps another)


def ended_runs(con, per_game: list[float], beside: int = 0, minutes: int = 20, games: int = 20, load=LOAD):
    """Ended trainings of SHAPE at ``load``, each with ``beside`` trainings running beside it all along."""
    ids = []
    for index, rate in enumerate(per_game):
        start = T0 + 1_000_000 + next(RUN_SLOTS) * 10_000
        end = start + minutes * 60 + 60
        others = [add_job(con, f'other{index}-{n}', start - 10, end + 10, games=8,
                          shape=jobspeed.shape('x', 8, None)) for n in range(beside)]
        job_id = add_job(con, f'run{index}', start, end, games=games)
        add_samples(con, job_id, start + 30, [rate * games] * (minutes * 60 // 120), load=load)
        ids.append((job_id, others))
    return ids


def job(con, job_id: int) -> dict:
    return q.read_jobs(con, 'id = ?', (job_id,))[0]


def test_the_shape_and_the_lookahead_spelling():
    assert jobspeed.network_name({'arch': 'hitnet', 'hidden_dim': 768}) == 'hitnet-768'
    assert jobspeed.network_name({'arch': 'hitnet', 'hidden_dim': 768}, 'graphs') == 'hitnet-768 graphs'
    assert jobspeed.network_name({'hidden_dim': 256}) == 'zelda-256'
    assert jobspeed.lookahead_text({'candidates': 4, 'share': 0.25}) == '4:0.25'
    assert jobspeed.lookahead_text(None) is None
    assert SHAPE == 'hitnet-768 eager, 20 games, look-ahead 4:0.25'
    assert jobspeed.band(14.9) == 0 and jobspeed.band(15.0) == 1 and jobspeed.band(44.9) == 2
    assert jobspeed.shape('zelda-256', 8, None) == 'zelda-256, 8 games, look-ahead off'


def test_the_normal_is_the_median_of_three_ended_runs_at_a_similar_load_whatever_ran_beside(con):
    """Slow205b (Dec 15) and Dec 18: a rollout-bound training's speed follows the load (on the 20-game graphs shape
    61 steps a second a game at load 15-30, 48 at 30-45, 34 at 45-60), and at one load the trainings beside it change
    nothing.  The normal is the median of the ended runs in the load's band of 15 (3 runs or more), at their mean
    load; between two bands' anchors the line between their medians, so it moves with the load and steps nowhere;
    in a band without one, none."""
    assert jobspeed.Normals(con).normal(SHAPE, 20.0) is None                     # no record: no normal
    ended_runs(con, [40.0, 50.0], beside=1, load=20.0)
    assert jobspeed.Normals(con).normal(SHAPE, 20.0) is None                     # two runs are not enough
    ended_runs(con, [60.0], beside=0, load=20.0)                                 # beside nothing: as good a run
    normal = jobspeed.Normals(con).normal(SHAPE, 20.0)
    assert normal.per_game == pytest.approx(50.0) and len(normal.runs) == 3
    assert jobspeed.Normals(con).normal(SHAPE, 29.0).per_game == pytest.approx(50.0)    # past the anchor: its own
    assert jobspeed.Normals(con).normal(SHAPE, 31.0) is None                    # band 30-45 has none
    assert jobspeed.Normals(con).normal(SHAPE, None) is None
    ended_runs(con, [30.0, 30.0, 30.0], load=35.0)
    normals = jobspeed.Normals(con)
    assert normals.normal(SHAPE, 35.0).per_game == pytest.approx(30.0)
    assert normals.normal(SHAPE, 27.5).per_game == pytest.approx(40.0)          # halfway between 20 and 35
    below, above = normals.normal(SHAPE, 29.999), normals.normal(SHAPE, 30.0)   # the band's edge: no step
    assert below.per_game == pytest.approx(above.per_game, abs=0.01) and len(above.runs) == 6
    assert normals.normal(SHAPE, 44.0).per_game == pytest.approx(30.0)          # beyond the last anchor: its own
    assert 'a game at load 35 (ended runs at loads like it: 3)' in normals.normal(SHAPE, 35.0).text(20)


def test_a_run_needs_ten_minutes_at_a_load_to_count(con):
    ended_runs(con, [40.0, 50.0, 60.0], beside=0, minutes=8)
    assert jobspeed.Normals(con).normal(SHAPE, LOAD) is None
    ended_runs(con, [40.0, 50.0, 60.0], beside=0, minutes=12)
    assert jobspeed.Normals(con).normal(SHAPE, LOAD).per_game == pytest.approx(50.0)


def test_slow_is_a_quarter_below_the_normal_for_more_than_ten_minutes_and_names_what_ran_beside(con):
    ended_runs(con, [50.0, 50.0, 50.0], beside=1)       # normal: 50 a game, 1,000 steps a second beside 1 training
    start = T0 + 100_000
    other = add_job(con, 'beside', start - 10, kind='train', games=8, shape='y')
    evaluation = add_job(con, 'an-eval', start - 10, kind='eval')
    running = add_job(con, 'slowish', start)
    add_samples(con, running, start + 30, [1000.0] * 5 + [700.0] * 5)      # 30% below for exactly 10 minutes
    mark = jobspeed.judge(con, job(con, running), start + 30 + 10 * 120)
    assert mark['state'] == 'ok' and mark['normal_sps'] == pytest.approx(1000.0)
    add_samples(con, running, start + 30 + 10 * 120, [700.0], steps=job_steps(con, running))
    mark = jobspeed.judge(con, job(con, running), start + 30 + 11 * 120)
    assert mark['state'] == 'slow' and mark['below'] == pytest.approx(0.3)
    assert mark['since'] == pytest.approx(start + 30 + 5 * 120)
    assert set(mark['others']) == {other, evaluation}
    row = job(con, running)
    row['speed_mark'] = mark
    line = jobspeed.slow_line(con, row)
    assert line.startswith('SLOW: 30% below its normal (700 steps/s against 1,000) for 12 minutes since')
    assert f'#{other} beside (train)' in line and f'1 other job (#{evaluation} eval)' in line
    # Back at speed: no longer SLOW (a dip of 20% is within bounds).
    add_samples(con, running, start + 30 + 11 * 120, [800.0] * 6, steps=job_steps(con, running))
    assert jobspeed.judge(con, job(con, running), start + 30 + 17 * 120)['state'] == 'ok'


def job_steps(con, job_id: int) -> float:
    return jobspeed.samples(con, job_id)[-1]['steps']


def test_the_last_line_says_in_bounds_out_of_bounds_or_no_normal(con):
    ended_runs(con, [50.0, 50.0, 50.0], beside=0)
    fine = add_job(con, 'fine', T0 + 100_000, T0 + 100_000 + 1300)
    add_samples(con, fine, T0 + 100_000, [950.0] * 10)
    line = jobspeed.final_line(con, job(con, fine))
    assert line.startswith(f'#{fine} fine (train) completed speed: 950 steps/s mean (47.5 a game) [{SHAPE}], '
                           'normal 1,000 (50.0 a game)')
    assert line.endswith('IN BOUNDS; nothing else ran beside it')
    slow = add_job(con, 'slow', T0 + 200_000, T0 + 200_000 + 1300)
    add_samples(con, slow, T0 + 200_000, [1000.0] * 4 + [600.0] * 6)
    assert ': OUT OF BOUNDS: 40% below its normal for 12 minutes' in jobspeed.final_line(con, job(con, slow))
    # A mean more than a quarter below, without ten minutes in a row of it, is out of bounds too.
    choppy = add_job(con, 'choppy', T0 + 300_000, T0 + 300_000 + 1300)
    add_samples(con, choppy, T0 + 300_000, [500.0, 900.0] * 5)
    assert 'OUT OF BOUNDS: its mean 30% below its normal' in jobspeed.final_line(con, job(con, choppy))
    other = add_job(con, 'other-shape', T0 + 400_000, T0 + 400_000 + 1300, shape='zelda-256, 8 games, look-ahead off',
                    games=8)
    add_samples(con, other, T0 + 400_000, [400.0] * 10)
    assert 'NO NORMAL' in jobspeed.final_line(con, job(con, other))
    assert jobspeed.final_line(con, job(con, add_job(con, 'an-eval', T0, T0 + 10, kind='eval'))) is None


def test_the_watch_samples_judges_and_says_slow_once_then_back(con, tmp_path):
    ended_runs(con, [50.0, 50.0, 50.0], beside=0)
    running = add_job(con, 'watched', T0 + 100_000)
    said = []
    watch = jobspeed.Watch(running, said.append, tmp_path)
    steps = 0.0
    for index in range(14):
        steps += (1000.0 if index < 3 or index >= 11 else 500.0) * 120
        con.execute("UPDATE jobs SET speed = json_set(speed, '$.steps', ?) WHERE id = ?", (steps, running))
        mark = watch.tick(T0 + 100_000 + index * 120)
    rows = jobspeed.samples(con, running)
    assert len(rows) == 14 and rows[-1]['load'] == pytest.approx(12.5)
    assert mark['state'] == 'ok'
    slow = [line for line in said if 'SLOW' in line]
    assert len(slow) == 1 and '50% below its normal' in slow[0] and '(a notice: the job goes on)' in slow[0]
    assert sum('speed back within bounds' in line for line in said) == 1
    assert job(con, running)['speed_mark']['state'] == 'ok'


def test_an_interval_at_a_load_without_a_normal_neither_ends_a_slow_stretch_nor_counts_in_it(con):
    """The design review (Dec 18): a training slow, then two minutes at a load the record doesn't reach, then slow
    again is SLOW once its judged slow time passes ten minutes; the unjudged minutes don't count, and its last line
    says what share of the run was judged."""
    ended_runs(con, [50.0, 50.0, 50.0])                     # 1,000 steps a second at load 12.5 (band 0-15)
    start = T0 + 500_000
    running = add_job(con, 'bridged', start, start + 1100)
    add_samples(con, running, start, [700.0] * 8, load=[LOAD] * 3 + [80.0] * 2 + [LOAD] * 3)
    mark = jobspeed.judge(con, job(con, running), start + 8 * 120)
    assert mark['state'] == 'slow' and mark['since'] == pytest.approx(start)
    line = jobspeed.final_line(con, job(con, running))
    assert ', judged over 75% of its run (the loads the record reaches): OUT OF BOUNDS: 30% below its normal for 12 ' \
           'minutes' in line
    short = add_job(con, 'short-slow', start + 10_000, start + 11_100)
    add_samples(con, short, start + 10_000, [700.0] * 8, load=[LOAD] * 2 + [80.0] * 4 + [LOAD] * 2)
    assert jobspeed.judge(con, job(con, short), start + 10_000 + 8 * 120)['state'] != 'slow'   # 8 judged minutes


def test_the_watch_says_slow_once_through_intervals_out_of_the_records_reach(con, tmp_path):
    """The code review (Dec 18): a SLOW training whose newest interval is at a load the record doesn't reach stays
    SLOW (the stretch goes on through it), so the wrapper's watch says neither "back within bounds" nor SLOW again;
    it says "back" once a judged interval is within bounds."""
    ended_runs(con, [50.0, 50.0, 50.0])                     # 1,000 steps a second at load 12.5
    running = add_job(con, 'reach', T0 + 200_000)
    said, marks, steps = [], [], 0.0
    watch = jobspeed.Watch(running, said.append, tmp_path)
    for index in range(16):
        (tmp_path / 'loadavg').write_text(f"{80.0 if index in (8, 9) else LOAD:.2f} 11.00 10.00 3/900 1\n")
        steps += (1000.0 if index >= 13 else 500.0) * 120
        con.execute("UPDATE jobs SET speed = json_set(speed, '$.steps', ?) WHERE id = ?", (steps, running))
        marks.append(watch.tick(T0 + 200_000 + index * 120)['state'])
    assert marks[7:13] == ['slow'] * 6 and marks[-1] == 'ok'
    assert sum('SLOW' in line for line in said) == 1
    assert sum('speed back within bounds' in line for line in said) == 1


def test_a_job_that_reports_a_trainings_speed_becomes_a_training(con, tmp_path):
    """A script that trains without ``--training`` (its command names no training's entry point) is made one at its
    first speed sample: kind ``train`` (it counts toward the machine's max-trainings from then), the
    ``undeclared-training`` flag on its row and a note in its log."""
    script = add_job(con, 'trains-quietly', T0 + 600_000, kind='script')
    con.execute("UPDATE jobs SET speed = ? WHERE id = ?",
                (json.dumps({'steps': 1000.0, 'games': 20, 'shape': SHAPE}), script))
    said = []
    jobspeed.Watch(script, said.append, tmp_path).tick(T0 + 600_120)
    row = job(con, script)
    assert row['kind'] == q.TRAINING_KIND and row['flags'] == [jobspeed.UNDECLARED]
    assert said[0].startswith(f'#{script} note undeclared-training: ')
    jobspeed.Watch(script, said.append, tmp_path).tick(T0 + 600_240)
    assert job(con, script)['flags'] == [jobspeed.UNDECLARED] and len(said) == 1     # once


def test_jobs_speed_writes_the_report_of_the_job_it_runs_in(con, tmp_path, monkeypatch):
    running = add_job(con, 'reporting', T0)
    monkeypatch.setenv(jobs.JOB_ID_ENV, str(running))
    speed = jobs.Speed('hitnet-768 eager', 20, '4:0.25', total=1000.0, began=T0)
    readings = iter([5200.0, 4800.0])     # the process's GPU memory, read once a GPU_SECONDS (here: each update)
    monkeypatch.setattr(jobspeed, 'gpu_megabytes', lambda pid=None: next(readings))
    monkeypatch.setattr(jobs.Speed, 'GPU_SECONDS', 0.0)
    monkeypatch.setattr(jobs.time, 'time', lambda: T0 + 10.0)
    speed.update(5000.0, rollout=520.0)
    monkeypatch.setattr(jobs.time, 'time', lambda: T0 + 20.0)
    report = speed.update(9000.0, rollout=410.0)
    assert report['sps'] == pytest.approx(400.0) and report['mean'] == pytest.approx(450.0)
    assert report['gpu_mb'] == 4800.0 and report['gpu_peak_mb'] == 5200.0
    assert job(con, running)['speed'] == {**report, 'ts': T0 + 20.0}
    assert job(con, running)['speed']['shape'] == SHAPE
    add_samples(con, running, T0 + 30, [450.0] * 3)
    assert ', GPU memory peak 5.1 GB, ' in jobspeed.final_line(con, job(con, running))


def test_backfill_reads_a_run_folder_named_by_the_jobs_log(con, tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'run.json').write_text(json.dumps({
        'envs': {'darknut@d3first': 20}, 'model_config': {'arch': 'hitnet', 'hidden_dim': 768},
        'manifest': {'training': {'try_others': {'candidates': 4, 'share': 0.25}}}}))
    lines = [json.dumps({'iteration': i, 'time': T0 + 20 * i, 'steps': 16380 * i, 'rollout/steps': 16380,
                         'charts/SPS': 819.0, 'charts/rollout_SPS': 830.0}) for i in range(1, 40)]
    (run / 'metrics.jsonl').write_text('\n'.join(lines) + '\n')
    trained = add_job(con, 'darknut', T0, T0 + 900)
    con.execute("UPDATE jobs SET speed = NULL WHERE id = ?", (trained,))
    detached = tmp_path / 'detached'
    detached.mkdir()
    (detached / 'tfjob-a-t-darknut-120000-1.log').write_text(
        f"triforce job: #{trained} a-t-darknut (train) starts (regular-1, nice 15)\n"
        f"[lab] gen1-darknut run=s1 dir={run} arch=hitnet parameters=4,960,388 envs={{'darknut@d3first': 20}}\n")
    assert jobspeed.backfill(con, detached, say=lambda text: None) == 1
    report = job(con, trained)['speed']
    assert report['shape'] == SHAPE and report['steps'] == pytest.approx(16380 * 39)
    assert report['sps'] == pytest.approx(819.0) and report['backfilled'] == str(run)
    rows = jobspeed.samples(con, trained)
    assert len(rows) == 8 and all(row['load'] is None for row in rows)
    assert rows[1]['rate'] == pytest.approx(819.0)
    assert jobspeed.backfill(con, detached, say=lambda text: None) == 1      # again: nothing new, nothing doubled
    assert len(jobspeed.samples(con, trained)) == 8


WRAPPER = r'''
import sys
from triforce import jobqueue, job, jobspeed
jobqueue.POLL_SECONDS = 0.1
jobspeed.SAMPLE_SECONDS = 0.3
sys.exit(job.main(sys.argv[1:]))
'''

TRAINING = r'''
import time
from triforce import jobs
speed = jobs.Speed('hitnet-768 eager', 20, '4:0.25')
for i in range(1, 9):
    time.sleep(0.25)
    speed.update(1000.0 * i, rollout=4100.0)
'''


def test_a_training_job_ends_on_its_speed_line_and_job_speed_answers_from_the_db(tmp_path):
    env = {key: value for key, value in os.environ.items()
           if key not in (jobs.JOB_ID_ENV, jobs.JOB_LABEL_ENV, jobs.JOB_ESTIMATE_ENV)}
    env.update({q.QUEUE_DIR_ENV: str(tmp_path), q.LOADAVG_ENV: str(tmp_path / 'loadavg')})
    (tmp_path / 'loadavg').write_text('3.00 2.00 1.00 1/100 1\n')
    out = subprocess.run([sys.executable, '-c', WRAPPER, 'run', '--agent', 'a', '--task', 't', '--subtask', 's',
                          '--desc', 'a pretend training', '--timeout', '1m', '--', sys.executable, '-c', TRAINING],
                         env=env, capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 0, out.stdout + out.stderr
    last = out.stderr.strip().splitlines()[-1]       # the wrapper speaks on stderr (the job's log has both)
    assert last.startswith('triforce job: #1 a-t-s (') and ' speed: ' in last and f'[{SHAPE}]' in last
    assert 'NO NORMAL' in last or 'BOUNDS' in last
    shown = subprocess.run([sys.executable, '-m', 'triforce.job', 'speed', '1'], env=env, capture_output=True,
                           text=True, timeout=60, check=False).stdout
    assert f'#1 a-t-s [{SHAPE}] completed' in shown and '8,000 steps' in shown
    series = subprocess.run([sys.executable, '-m', 'triforce.job', 'speed', '--series', '1'], env=env,
                            capture_output=True, text=True, timeout=60, check=False).stdout
    assert len(series.strip().splitlines()) >= 4 and '3.0' in series

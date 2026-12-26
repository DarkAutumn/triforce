"""The job queue without processes (``triforce.jobqueue``, ``triforce.job``, ``triforce.jobs``): the rates refitted
from the history and the calibration, the overrun flag, the graphics memory looked up from the record, the texts
``triforce job list`` and the GUI show, the parameters ``triforce job run`` requires or refuses, which commands the
queue measures, the tool side's reports, and a locked database waited out.  Which job starts next is
``test_jobline.py``'s; real wrappers waiting their turn are in ``test_job_queue.py``.  No test reads the machine's
load average or queue."""

import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import pytest

from triforce import jobqueue as q
from triforce import gpu, job, jobline, jobs, land, libraries

NOW = 1_800_000_000.0


@pytest.fixture(autouse=True)
def no_machine_load(tmp_path_factory, monkeypatch):
    """A load average nobody can read (a file that isn't there) unless a test makes one up."""
    monkeypatch.setenv(jobline.LOADAVG_ENV, str(tmp_path_factory.mktemp('load') / 'none'))


def row(job_id: int, estimate=None, status='queued', queued=NOW, place=None, priority=2, **extra):
    return {'id': job_id, 'estimate': estimate, 'status': status, 'queued_ts': queued, 'place': place,
            'priority': priority, 'name': f'job{job_id}', 'kind': 'script', **extra}


def test_no_test_changes_the_machines_queue(monkeypatch, tmp_path):
    """Dec 18: a branch's suite run by ``triforce job test`` changed the live ``queue.db``'s schema with the branch's
    code (its progress report connected with ``connect``, which then added this code's columns).  Under pytest the
    queue's folder is never the machine's, by ``$TRIFORCE_QUEUE_DIR`` or by its default (``$XDG_STATE_HOME``, the
    session's own); what reaches the machine's queue from a test session (the suite's progress,
    ``conftest._report_suite``; its timing log's job, ``testlog.job_fields``, read before ``conftest.py`` replaces
    the job's environment; a tool's reports, ``jobs._execute``) goes through ``jobqueue.reporter`` alone, which
    changes no schema (the next test)."""
    from triforce import testlog  # pylint: disable=import-outside-toplevel
    from . import conftest
    machine = (Path.home() / '.local' / 'state' / 'triforce').resolve()
    assert Path(q.queue_dir()).resolve() != machine
    monkeypatch.delenv(q.QUEUE_DIR_ENV)
    assert Path(q.queue_dir()).resolve() != machine
    connected, reported = [], []
    monkeypatch.setattr(q, 'connect', lambda *args, **kwargs: connected.append(args))
    monkeypatch.setattr(q, 'reporter', lambda *args, **kwargs: reported.append(args))     # None: no queue there
    session = conftest._session                 # pylint: disable=protected-access
    for key, value in (('job', ('7', str(tmp_path))), ('tests', [1, 2, time.monotonic()]), ('reported', 0.0)):
        monkeypatch.setitem(session, key, value)
    conftest._report_suite(force=True)          # pylint: disable=protected-access
    monkeypatch.setenv(jobs.JOB_ID_ENV, '7')
    monkeypatch.setattr(jobs, '_PROGRESS', {})
    assert testlog.job_fields() == {'id': 7, 'label': None, 'agent': None, 'task': None, 'subtask': None}
    jobs.progress(1, 2, 'things', force=True)
    assert not connected and len(reported) == 3


def history(kind: str, work: dict, estimate: float, actual: float, at: float, status='completed') -> dict:
    return {'kind': kind, 'work': work, 'estimate': estimate, 'actual': actual, 'status': status, 'finished_ts': at}


def test_rates_are_refitted_from_the_latest_completed_jobs_and_calibration_compares_per_kind():
    assert q.rates([]) == q.DEFAULT_RATES
    rows = [history('chain', {'chain_steps': 1000}, 2.6, 5.0, at=i) for i in range(30)]
    rows += [history('chain', {'chain_steps': 1000}, 2.6, 500.0, at=-1)]              # older than the window
    rows += [history('chain', {'chain_steps': 1000}, 2.6, 900.0, at=99, status='failed')]
    assert q.rates(rows)['chain_steps'] == pytest.approx(0.005)
    mixed = [history('round', {'train_steps': 1_000_000, 'chain_steps': 1000}, 450, 445.0, at=1)]
    assert q.rates(rows + mixed)['train_steps'] == pytest.approx((445.0 - 1000 * 0.005) / 1_000_000)
    assert q.estimate({'chain_steps': 2000}, {'chain_steps': 0.005}) == pytest.approx(10.0)
    (chain,) = q.calibration(rows[:3] + [history('chain', {}, 10.0, 40.0, at=50)])
    assert chain['kind'] == 'chain' and chain['jobs'] == 4 and chain['worst'] == pytest.approx(4.0)
    assert chain['median'] == pytest.approx(5.0 / 2.6)


def chain(shape: str, runs: int, steps: int, seconds=None, parallel: int = 10, name=None) -> dict:
    """One chain of a job's work (``runner.chain_entry``), with the ``seconds`` it took once it ended."""
    return {'shape': shape, 'runs': runs, 'parallel': parallel, 'steps': steps,
            **({'seconds': seconds} if seconds is not None else {}), **({'name': name} if name else {})}


def chain_row(at: float, *chains, actual: float = 100.0) -> dict:
    return history('chain', {'chain_steps': sum(c['runs'] * c['steps'] for c in chains), 'chains': list(chains)},
                   1.0, actual, at)


def test_a_chain_is_estimated_by_its_shapes_last_chains_and_an_unseen_shape_by_the_rate_per_step():
    """The owner, Nov 23: "Fix the estimate [...] It would have been fine if not for estimating 37 hours"."""
    start = q.CHAIN_START_SECONDS
    # Dungeon 3 (18 steps asked): 1000 runs at parallel 10 took 1010 s, 1110 s, 910 s: 10, 11, 9 run-seconds.
    rows = [chain_row(i, chain('d3first:6-24', 1000, 18, start + 100 * per_run))
            for i, per_run in enumerate((10.0, 11.0, 9.0))]
    model = q.chain_model(rows)
    assert model.shapes == {'d3first:6-24': pytest.approx(10.0)}       # the median of the window
    unit_rates = q.rates(rows)
    asked = chain('d3first:6-24', 200, 18)
    assert q.estimate({'chain_steps': 3600, 'chains': [asked]}, unit_rates, model) == pytest.approx(start + 200)
    # A shape never seen while nothing is learned: its asked steps at the rate per step, as before.
    full = chain('d3first:0-290', 1000, 290)
    seconds = q.estimate({'chain_steps': 290_000, 'chains': [full]}, unit_rates, q.ChainModel())
    assert seconds == pytest.approx(290_000 * unit_rates['chain_steps'])
    # A shape never seen beside learned ones: the learned shape nearest in steps asked, of its own route when
    # there is one, by the square root of the steps' ratio (runs die on the way: time does not grow with steps).
    far = q.ChainModel({'d3first:6-24': 10.0, 'd3first:61-290': 80.0, 'd2first:0-300': 500.0},
                       {'d3first:6-24': 18, 'd3first:61-290': 229, 'd2first:0-300': 300})
    assert far.run_seconds(full) == pytest.approx(80.0 * (290 / 229) ** 0.5)
    assert far.run_seconds(chain('d3first:30-38', 100, 8)) == pytest.approx(10.0 * (8 / 18) ** 0.5)
    assert far.run_seconds(chain('first-quest:0-300', 100, 300)) == pytest.approx(500.0)   # no shape of its route
    assert q.estimate({'chain_steps': 290_000, 'chains': [full]}, unit_rates, model) == \
        pytest.approx(start + 1000 * 10.0 * (290 / 18) ** 0.5 / 10)
    # One outlier (a loaded machine: 50 run-seconds) among the window moves the median one sample, not 5x.
    slow = rows + [chain_row(3, chain('d3first:6-24', 1000, 18, start + 100 * 50.0))]
    assert q.chain_model(slow).shapes['d3first:6-24'] == pytest.approx(11.0)
    # Only the window's latest count: three slow chains in a row are the shape's time now.
    later = slow + [chain_row(4 + i, chain('d3first:6-24', 1000, 18, start + 100 * 40.0)) for i in range(2)]
    assert q.chain_model(later).shapes['d3first:6-24'] == pytest.approx(40.0)


def test_a_smoke_of_a_few_runs_teaches_no_shape_and_runs_fewer_than_the_envs_play_side_by_side():
    """The owner, Nov 24: the 250 test was shown at 3 hours ("queued express despite being multihour").  Its
    shape's only sample was a 5-run smoke at --parallel 10 that took 233 s, read as 445 s a run."""
    start = q.CHAIN_START_SECONDS
    smoke = chain_row(0, chain('d3first:0-290:power-on', 5, 290, 233.0))
    assert q.chain_model([smoke]).shapes == {}
    unit_rates = q.rates([smoke])
    asked = chain('d3first:0-290:power-on', 250, 290, parallel=20)
    assert q.estimate({'chain_steps': 72_500, 'chains': [asked]}, unit_rates, q.chain_model([smoke])) == \
        pytest.approx(72_500 * unit_rates['chain_steps'])
    # A real one teaches it: 250 runs on 20 envs in 22 minutes are 104.8 run-seconds, and the smoke changes nothing.
    real = chain_row(1, chain('d3first:0-290:power-on', 250, 290, 1320.0, parallel=20))
    model = q.chain_model([smoke, real, chain_row(2, chain('d3first:0-290:power-on', 5, 290, 233.0))])
    assert model.shapes == {'d3first:0-290:power-on': pytest.approx(104.8)}
    assert model.seconds(asked) == pytest.approx(1320.0)
    # Asked for fewer runs than envs, only as many games play side by side as there are runs: 8 runs on 20 envs
    # take one run's time, not 8/20 of it.
    assert model.seconds(chain('d3first:0-290:power-on', 8, 290, parallel=20)) == pytest.approx(start + 104.8)
    assert q.chain_lanes({'runs': 30, 'parallel': 20}) == 20 and q.chain_lanes({'runs': 0, 'parallel': 20}) == 1


def test_a_batch_is_the_sum_of_its_chains_and_learns_each_from_its_plan_entry():
    start = q.CHAIN_START_SECONDS
    d3, post = chain('d3first:6-24', 1000, 18, name='d3'), chain('d3first:24-31', 1000, 7, name='post-d3')
    work = {'chain_steps': 25_000, 'eval_episodes': 100, 'chains': [d3, post]}
    plan = {'runs': [{'name': 'd3', 'status': 'ok', 'wall_seconds': start + 1000.0},
                     {'name': 'post-d3', 'status': 'ok', 'wall_seconds': start + 200.0},
                     {'name': 'family', 'status': 'ok', 'wall_seconds': 50.0}]}
    recorded = q.chain_seconds(work, 9999.0, 'completed', plan)
    assert [c['seconds'] for c in recorded['chains']] == [start + 1000.0, start + 200.0]
    model = q.chain_model([history('batch', recorded, 1.0, 1300.0, 1)])
    assert model.shapes == {'d3first:6-24': pytest.approx(10.0), 'd3first:24-31': pytest.approx(2.0)}
    unit_rates = {**q.DEFAULT_RATES, 'eval_episodes': 0.5}
    assert q.estimate(work, unit_rates, model) == pytest.approx(2 * start + 1000 + 200 + 100 * 0.5)
    # An interrupted batch: its finished entries count, the stopped one doesn't; a lone chain that failed has none.
    stopped = {'runs': [{'name': 'd3', 'status': 'ok', 'wall_seconds': 500.0},
                        {'name': 'post-d3', 'status': 'interrupted'}]}
    assert ['seconds' in c for c in q.chain_seconds(work, 600.0, 'interrupted', stopped)['chains']] == [True, False]
    lone = {'chain_steps': 18, 'chains': [chain('d3first:6-24', 1, 18)]}
    assert 'seconds' not in q.chain_seconds(lone, 60.0, 'failed', None)['chains'][0]
    assert q.chain_seconds(lone, 60.0, 'completed', None)['chains'][0]['seconds'] == 60.0
    assert q.chain_seconds({'train_steps': 5}, 60.0, 'completed', None) == {'train_steps': 5}


def test_the_rates_per_unit_ignore_the_chains_list():
    rows = [chain_row(i, chain('d3first:6-24', 100, 10, 50.0), actual=5.0) for i in range(3)]
    assert q.rates(rows)['chain_steps'] == pytest.approx(0.005)


def test_a_running_job_past_twice_its_estimate_is_flagged():
    running = row(1, estimate=600, status='running', admitted_ts=NOW - 1300, place='regular-1')
    assert q.overrun(running, NOW) and 'OVERRUN' in q.tags(running, NOW)
    assert not q.overrun({**running, 'admitted_ts': NOW - 1100}, NOW)


def test_the_rows_texts():
    running = row(7, estimate=2400, status='running', place='regular-2', admitted_ts=NOW - 600, agent='Fresh40',
                  task='Retraining', subtask='d3', description='Train d3 on the new reward.', verb='run',
                  branch='r40-fresh', vram=6758.4, command=['triforce', 'train'],
                  progress={'steps': {'done': 250_000, 'total': 1_000_000, 'unit': 'steps', 'rate': 500.0}})
    lines = q.describe(running, NOW)
    assert lines[0] == 'Agent: Fresh40   Task: Retraining   Sub-task: d3'
    assert lines[1] == 'Train d3 on the new reward.'
    assert lines[2] == 'RUNNING regular-2  priority 2  6.6 GB  10m of ~40m'
    assert lines[3] == '[#####---------------] 250000/1e+06 steps  500 steps/s  ~25m left'
    counter = {**running, 'progress': {'runs': {'done': 12, 'total': None, 'unit': 'runs', 'rate': 0.5}}}
    assert q.describe(counter, NOW)[3] == '12 runs  0.5 runs/s  10m of ~40m'
    silent = {**running, 'progress': None}
    assert q.describe(silent, NOW)[3] == 'no progress data  10m of ~40m'
    queued = row(8, estimate=300, queued=NOW - 120, agent='A', task='T', subtask='S')
    assert q.tags(queued, NOW, place=2) == 'queued #2  priority 2  ~5m  waited 2m'
    assert q.tags({**queued, 'hold': 'memory'}, NOW) == 'queued  priority 2  ~5m  waited 2m  waits: memory'
    build = row(9, status='running', priority=1, place='fast-1', admitted_ts=NOW - 30,
                steps=[{'name': 'build', 'status': 'completed'}, {'name': 'test python', 'status': 'running'}])
    assert q.tags(build, NOW) == 'RUNNING fast-1  priority 1  30s  step 2/2: test python'
    ended = row(10, estimate=60, status='completed', admitted_ts=NOW - 90, finished_ts=NOW, exit_code=0,
                result='no golden path in 10 minutes')
    assert q.tags(ended, NOW) == 'completed exit 0 after 1m of ~1m  no golden path in 10 minutes'
    assert q.job_label('Fresh 40', 'Re/training', 'd3') == 'Fresh-40-Re-training-d3'


@pytest.mark.parametrize('text, seconds', [('90s', 90), ('40m', 2400), ('2h', 7200), ('1h30m', 5400)])
def test_durations(text, seconds):
    assert job.parse_duration(text) == seconds


@pytest.mark.parametrize('text', ['', '40', 'soon', '0m'])
def test_bad_durations(text):
    with pytest.raises(Exception):
        job.parse_duration(text)


def test_descriptions_and_refused_commands():
    assert job.check_description('  Measure the d3 segment. ') == 'Measure the d3 segment.'
    for bad in (None, '', '   ', 'x' * 121, 'one\ntwo'):
        with pytest.raises(job.JobError):
            job.check_description(bad)
    job.check_command(['python', 'script.py', '--timeout-ish'])
    for refused in (['nice', 'python'], ['/usr/bin/ionice', '-c3', 'x'], ['timeout', '10', 'x'],
                    ['env', 'CARGO_BUILD_JOBS=8', 'cargo'], [f'{gpu.BUDGET_ENV}=9000', 'python'], []):
        with pytest.raises(job.JobError):
            job.check_command(refused)


def test_a_command_that_names_a_trainings_entry_point_is_a_training():
    for command in (['bash', '-c', 'echo go; .venv/bin/python -m triforce.lab.train --name x'],
                    ['/x/.venv/bin/python', '-m', 'triforce.train', '--specialist', 'y'],
                    ['python', 'scripts/train_round.py', 'r1'], ['.venv/bin/triforce', 'train', '--specialist', 'x'],
                    ['tf', '--models-dir', 'm', 'train']):
        assert job.trains(command), command
    for command in (['triforce', 'eval-chain'], ['python', '-m', 'triforce.lab.trainer'],
                    ['python', '-m', 'triforce.lab.train_stats'], ['bash', 'scripts/retrain.sh'],
                    ['python', '-m', 'triforce.evaluate', '--train-args', 'x']):
        assert not job.trains(command), command
    assert job.job_ids('12') == [12] and job.job_ids('#12,#13') == [12, 13] and job.job_ids('12, 13') == [12, 13]
    for bad in ('', 'x', '0', '12,y'):
        with pytest.raises(Exception):
            job.job_ids(bad)


def test_inside_a_job_a_training_or_an_after_on_that_job_is_refused(tmp_path, monkeypatch, capsys):
    """A training run inside a job (not detached) would wait for a slot and memory its own job may hold, and a job
    ``--after`` the job it runs in, itself or through the ``--after`` of the jobs it names (the code review, Dec 18:
    #10 runs ``--after 11`` and #11 waits for #10), would wait for its own end: both refused before they join
    (exit 2)."""
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(tmp_path))
    con = q.connect(tmp_path)
    con.execute("INSERT INTO jobs (id, status, priority) VALUES (41, 'running', 2)")
    con.execute("INSERT INTO jobs (id, status, priority, after) VALUES (42, 'queued', 2, '[41]')")
    con.execute("INSERT INTO jobs (id, status, priority, after) VALUES (43, 'queued', 2, '[42]')")
    con.execute("INSERT INTO jobs (id, status, priority) VALUES (44, 'queued', 2)")
    con.close()
    monkeypatch.setenv(jobs.JOB_ID_ENV, '41')
    head = ['run', '--agent', 'A', '--task', 'T', '--subtask', 's', '--desc', 'Nested.', '--timeout', '5m']
    assert job.main([*head, '--vram', '6G', '--', 'bash', '-c', 'python -m triforce.lab.train']) == 2
    assert 'a training inside job #41 would wait for the slot and the graphics memory its own job holds' in (
        capsys.readouterr().err)
    assert job.main([*head, '--after', '41', '--', 'true']) == 2
    assert 'this command runs inside job #41, which would wait for this job' in capsys.readouterr().err
    assert job.main([*head, '--after', '44,43', '--', 'true']) == 2
    assert ('--after 43,44: this command runs inside job #41, which would wait for this job while it waits for #41 to '
            'end (through their own --after)') in capsys.readouterr().err


def test_only_the_program_is_refused_not_an_argument_that_reads_like_one():
    job.check_command(['python', '-m', 'pytest', '-k', 'timeout'])
    job.check_command(['env', 'A=1', 'python', 'nice'])
    job.check_command(['-k', 'timeout or nice'], options=True)       # the options of build, test and golden
    job.check_command([], options=True)
    for refused in (['env', '-i', 'A=1', 'nice', 'x'], ['A=1', 'timeout', '5', 'x'], ['env', 'TRIFORCE_JOB_ID=3', 'x']):
        with pytest.raises(job.JobError):
            job.check_command(refused)
    with pytest.raises(job.JobError):
        job.check_command(['CARGO_BUILD_JOBS=8'], options=True)


def test_an_older_checkouts_golden_racer_is_not_called_dry(tmp_path, monkeypatch):
    """A checkout whose tools do not answer the dry call (an old version's tree) would run its whole race outside
    the queue: ``golden`` refuses it and says how to run it."""
    (tmp_path / '.git').mkdir()
    (tmp_path / 'triforce').mkdir()
    (tmp_path / 'triforce' / 'jobs.py').write_text('# an old queue\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(job, 'ask_work', lambda *_: pytest.fail("the old racer was started"))
    assert job.main(['golden', '--agent', 'A', '--task', 'T', '--timeout', '10m']) == 2


def test_a_golden_race_is_archived_as_the_version_raced(tmp_path, monkeypatch):
    """``--version``, else the checkout's VERSION, goes to the archiver (a META says the code's version); an older
    checkout's archiver without ``--version`` is called as before."""
    (tmp_path / '.git').mkdir()
    (tmp_path / 'triforce').mkdir()
    (tmp_path / 'triforce' / 'jobs.py').write_text(f'{job.JOB_ESTIMATE_ENV}\n')
    (tmp_path / 'VERSION').write_text('9.9.9.9\n')
    (tmp_path / 'scripts').mkdir()
    archiver = tmp_path / 'scripts' / 'archive_replays.py'
    archiver.write_text("parser.add_argument('--version')\n")
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'golden-00000000-win.tfreplay').write_bytes(b'g')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(job, 'ask_work', lambda *_: {})
    monkeypatch.setattr(job, '_fields', lambda *args, **kwargs: {})
    afters, calls = [], []
    monkeypatch.setattr(job, 'run_job',
                        lambda fields, steps, timeout, on_timeout, after, **_: afters.append(after) or 0)
    monkeypatch.setattr(job.subprocess, 'run', lambda argv, **kwargs: calls.append(argv))
    golden = ['golden', '--agent', 'A', '--task', 'T', '--timeout', '10m', '--out', str(out)]
    for extra, named in (([], ['--version', '9.9.9.9']), (['--version', '9.9.9.8'], ['--version', '9.9.9.8'])):
        assert job.main([*golden, *extra]) == 0
        afters.pop()()
        assert calls.pop()[-2:] == named
    archiver.write_text('# an older archiver\n')
    assert job.main(golden) == 0
    afters.pop()()
    assert calls.pop()[-1] == str(out)


def test_the_database_gains_a_new_column_at_a_join_not_at_a_connection(tmp_path):
    con = q.connect(tmp_path)
    con.execute('ALTER TABLE jobs DROP COLUMN progress')           # a file written before the column existed
    con.close()
    con = q.connect(tmp_path)
    try:
        assert 'progress' not in {r['name'] for r in con.execute('PRAGMA table_info(jobs)')}
        q.setup(con)
        assert 'progress' in {r['name'] for r in con.execute('PRAGMA table_info(jobs)')}
    finally:
        con.close()


def hold(folder: Path, seconds: float) -> threading.Thread:
    """Another connection holding the queue's write lock (``BEGIN IMMEDIATE``) for ``seconds``, on a thread of its
    own; returns once it holds it."""
    held = threading.Event()

    def holder():
        con = q.connect(folder)
        con.execute('BEGIN IMMEDIATE')
        held.set()
        time.sleep(seconds)
        con.execute('COMMIT')
        con.close()
    thread = threading.Thread(target=holder, daemon=True)
    thread.start()
    assert held.wait(10)
    return thread


def test_a_transaction_waits_out_a_database_locked_past_the_busy_timeout_for_its_patience(tmp_path):
    """Nov 30: a commit stalled by the weekly fstrim held queue.db's write lock past the busy timeout (60 s) and five
    waiting wrappers died of "database is locked".  With a busy timeout of 0.05 s: no patience fails as before;
    a patience waits out a lock held 20 times the busy timeout, said at the first failure and when it is free;
    past the patience the error is raised."""
    q.connect(tmp_path).close()
    con = q.connect(tmp_path, busy=0.05)
    try:
        holder = hold(tmp_path, 1.0)
        with pytest.raises(sqlite3.OperationalError, match='locked'):
            with q.transaction(con):
                pass
        heard, began = [], time.monotonic()
        with q.transaction(con, 30.0, heard.append):
            con.execute("INSERT INTO settings (key, value, ts) VALUES ('mine', 'x', 0)")
        assert time.monotonic() - began >= 0.5
        holder.join()
        assert con.execute("SELECT count(*) FROM settings WHERE key = 'mine'").fetchone()[0] == 1
        assert len(heard) == 2 and "the queue's database is locked" in heard[0] and 'free again' in heard[1]
        holder = hold(tmp_path, 2.0)
        began = time.monotonic()
        with pytest.raises(sqlite3.OperationalError, match='locked'):
            with q.transaction(con, 0.5):
                pass
        assert 0.5 <= time.monotonic() - began < 1.9
        holder.join()
    finally:
        con.close()


def test_a_wrapper_waits_out_a_locked_database_and_its_bookkeeping_never_ends_the_job(tmp_path, monkeypatch,
                                                                                      capsys):
    """Every write of a wrapper waits a locked database out (``Wrapper.transaction``); a running job's steps or
    command pid still locked out past the wrapper's patience are said and left unrecorded, never raised (the job's
    commands would be killed with it)."""
    monkeypatch.setenv(jobs.JOB_ID_ENV, '0')
    monkeypatch.setattr(q, 'BUSY_SECONDS', 0.05)
    handled = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {signum: signal.getsignal(signum) for signum in handled}
    try:
        wrapper = job.Wrapper(tmp_path, patience=30.0)
        holder = hold(tmp_path, 1.0)
        job_id = wrapper.join({'agent': 'A', 'task': 'T', 'subtask': 's', 'verb': 'run', 'priority': 2})
        holder.join()
        assert "the queue's database is locked" in capsys.readouterr().err
        wrapper.patience = 0.3
        holder = hold(tmp_path, 1.5)
        wrapper.record(child=4242)
        wrapper.set_steps([{'name': 'python', 'status': 'running'}])
        holder.join()
        assert capsys.readouterr().err.count('not recorded') == 2
        wrapper.patience = 30.0
        holder = hold(tmp_path, 0.5)
        wrapper.finish('completed', 0)
        holder.join()
        (row,) = q.read_jobs(wrapper.con, 'id = ?', (job_id,))
        assert (row['status'], row['exit_code'], row['child'], row['steps']) == ('completed', 0, None, None)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def test_a_stop_is_noted_never_raised_from_the_handler(tmp_path, monkeypatch):
    monkeypatch.setenv(jobs.JOB_ID_ENV, '0')
    handled = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {signum: signal.getsignal(signum) for signum in handled}
    try:
        wrapper = job.Wrapper(tmp_path)
        wrapper._signal(signal.SIGTERM, None)       # pylint: disable=protected-access
        assert wrapper.stopped == signal.SIGTERM
        with pytest.raises(job.Stopped):
            wrapper.check_stop()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def test_which_commands_the_queue_measures(tmp_path):
    root = Path(__file__).resolve().parents[1]
    venv = str(root / '.venv' / 'bin')
    assert job.tool_of([f'{venv}/triforce', 'eval-chain', '--runs', '5'], tmp_path) == ('eval-chain', root)
    assert job.tool_of([f'{venv}/triforce', '--models-dir', 'm', 'train'], tmp_path)[0] == 'train'
    assert job.tool_of([f'{venv}/python', '-m', 'triforce.lab.bench', 'bench'], tmp_path)[0] == 'triforce.lab.bench'
    assert job.tool_of([f'{venv}/python', '-m', 'triforce.cli', 'eval-batch', 'x'], tmp_path)[0] == 'eval-batch'
    assert job.tool_of(['python', 'scripts/train_round.py', '--round', 'r'], root)[0] == 'train_round.py'
    assert job.tool_of(['uv', 'run', 'triforce', 'evaluate'], root)[0] == 'evaluate'
    assert job.tool_of([f'{venv}/python', 'scripts/experiments/r38_hit.py'], root) is None   # a script
    assert job.tool_of([f'{venv}/triforce', 'list'], tmp_path) is None
    old = tmp_path / 'old'                         # a checkout whose tools don't announce (an old version)
    (old / '.git').mkdir(parents=True)
    (old / 'triforce').mkdir()
    (old / 'triforce' / 'jobs.py').write_text("def begin_job(args): pass\n")
    assert job.tool_of(['python', 'scripts/full_runs.py', 'runs250'], old) is None


def test_announce_answers_the_dry_call_and_exits(tmp_path):
    answer = tmp_path / 'work.json'
    code = ("from triforce import jobs; jobs.announce('chain', jobs.work(chain_steps=12), 'c'); "
            "print('went on')")
    env = {**os.environ, jobs.JOB_ESTIMATE_ENV: str(answer)}
    env.pop(jobs.JOB_ID_ENV, None)
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, check=True,
                          stdin=subprocess.DEVNULL)
    assert 'went on' not in done.stdout
    assert json.loads(answer.read_text()) == {'kind': 'chain', 'work': {'chain_steps': 12}, 'name': 'c',
                                               'card': None}
    script = subprocess.run([sys.executable, '-c', "from triforce import jobs; jobs.require_job(); print('x')"],
                            capture_output=True, text=True, env=env, check=True, stdin=subprocess.DEVNULL)
    assert 'x' not in script.stdout and json.loads(answer.read_text())['kind'] == 'script'


def test_progress_and_the_plan_go_to_the_jobs_row(tmp_path, monkeypatch):
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(tmp_path))
    con = q.connect(tmp_path)
    try:
        job_id = con.execute("INSERT INTO jobs (status, priority) VALUES ('running', 2)").lastrowid
        monkeypatch.setenv(jobs.JOB_ID_ENV, str(job_id))
        monkeypatch.setattr(jobs, '_PROGRESS', {})
        jobs.progress(5, 10, 'files')
        jobs.progress(6, 10, 'files')                  # rate-limited: not written
        jobs.progress(2, None, 'runs', label='runs played')
        jobs.record_plan(tmp_path / 'logs' / 'a', tmp_path / 'logs' / 'a' / 'training.json')
        jobs.record_plan(tmp_path / 'logs' / 'b', None)                  # the first plan stays
        (stored,) = q.read_jobs(con)
    finally:
        con.close()
    assert stored['progress']['files']['done'] == 5 and stored['progress']['files']['total'] == 10
    assert stored['progress']['runs played'] == {**stored['progress']['runs played'], 'done': 2, 'total': None}
    assert stored['log_dir'].endswith('logs/a')


def test_job_imports_without_the_native_module_or_torch():
    code = ("import sys, triforce.cli, triforce.job; "
            "assert 'triforce._native' not in sys.modules and 'torch' not in sys.modules")
    subprocess.run([sys.executable, '-c', code], check=True)


def test_a_golden_race_that_runs_out_of_time_is_a_result(tmp_path, monkeypatch):
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(jobs.JOB_ID_ENV, '0')           # the wrapper names its job in its own environment
    stops = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    previous = {signum: signal.getsignal(signum) for signum in stops}    # the wrapper handles the stop signals
    fields = {'agent': 'A', 'task': 'T', 'subtask': 'v', 'description': 'd', 'verb': 'golden', 'priority': 2,
              'kind': 'golden', 'name': 'A-T-v', 'command': ['sleep'], 'estimate': 1.0}
    archived = []
    started = time.monotonic()
    try:
        code = job.run_job(fields, [job.Step('golden', ['sleep', '30'], tmp_path)], timeout=1.0,
                           on_timeout=lambda: 'no golden path in 1 minutes', after=lambda: archived.append(True))
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    assert code == 0 and archived == [True] and time.monotonic() - started < 25
    con = q.connect(tmp_path)
    try:
        (stored,) = q.read_jobs(con)
        (past,) = q.read_history(con)
    finally:
        con.close()
    assert stored['status'] == 'completed' and stored['result'] == 'no golden path in 1 minutes'
    assert past['kind'] == 'golden' and past['estimate'] == 1.0 and past['actual'] >= 1.0


def test_one_worktree_under_two_agent_names_is_warned_about(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(jobs.JOB_ID_ENV, '0')
    fields = {'agent': 'Fresh40', 'task': 'T', 'subtask': 's', 'verb': 'run', 'priority': 2,
              'checkout': '/w/triforce-r40-fresh'}
    first = job.Wrapper(tmp_path)
    first.join(fields)
    first.finish('completed', 0)
    second = job.Wrapper(tmp_path)
    second.join({**fields, 'agent': 'r40-fresh'})
    second.finish('completed', 0)
    assert 'ran jobs as Fresh40 before' in capsys.readouterr().err
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, signal.SIG_DFL if signum != signal.SIGINT else signal.default_int_handler)


def test_setup_makes_the_worktree_its_links_venv_and_build_as_one_entry(tmp_path, monkeypatch):
    main = tmp_path / 'triforce'
    for name in ('roms', 'trajectories', 'models', 'triforce/states/harvested'):
        (main / name).mkdir(parents=True)
    monkeypatch.setattr(job, 'main_checkout', lambda cwd: main)
    monkeypatch.setattr(libraries, 'lock_problem', lambda repo, commit: None)
    seen = {}

    def run_job(fields, steps, timeout=None, **_):
        seen.update(fields=fields, steps=steps)
        (tmp_path / 'triforce-r41-x' / 'triforce' / 'states').mkdir(parents=True)     # the checkout's tracked folder
        return steps[1].command()
    monkeypatch.setattr(job, 'run_job', run_job)
    assert job.main(['setup', 'r41-x']) == 0
    assert (seen['fields']['verb'], seen['fields']['priority']) == ('setup', 1)
    assert [step.name for step in seen['steps']] == ['worktree', 'links', 'venv', 'build requirement', 'install',
                                                     'build', 'stamp']
    # maturin goes in on its own (the lock doesn't name it, and without it `triforce job build` can't run): it is
    # pyproject.toml's build requirement.
    (need,) = [step for step in seen['steps'] if step.name == 'build requirement']
    pyproject = tomllib.loads((Path(job.__file__).parents[1] / 'pyproject.toml').read_text())
    assert need.command[-1] == job.BUILD_REQUIREMENT and pyproject['build-system']['requires'] == [need.command[-1]]
    (install,) = [step for step in seen['steps'] if step.name == 'install']
    assert install.command[:3] == ['uv', 'sync', '--locked'] and install.cwd == tmp_path / 'triforce-r41-x'
    assert seen['steps'][0].command[-3:] == ['-b', 'r41-x', 'main']
    target = tmp_path / 'triforce-r41-x'
    assert all((target / name).resolve() == main / name
               for name in ('roms', 'trajectories', 'triforce/states/harvested'))    # the data no checkout tracks
    assert not (target / 'models').exists()       # a worktree's runs and pointers stay its own
    (build,) = [step for step in seen['steps'] if step.name == 'build']
    assert build.env['CARGO_BUILD_JOBS'] == str(job.CARGO_JOBS)


def test_setup_refuses_a_start_whose_lock_is_out_of_date(tmp_path, monkeypatch, capsys):
    """The lock of the commit it starts from, before a worktree is made or a job joins; --frozen-lock installs it."""
    main = tmp_path / 'triforce'
    main.mkdir()
    monkeypatch.chdir(main)

    def git(*args):
        subprocess.run(['git', '-c', 'user.email=t@t', '-c', 'user.name=t', *args], check=True, capture_output=True)
    project = '[project]\nname = "x"\nversion = "{}"\nrequires-python = ">=3.12"\n'
    (main / 'pyproject.toml').write_text(project.format('1.0'))
    subprocess.run(['uv', 'lock', '--offline'], check=True, capture_output=True)
    git('init', '-q', '-b', 'main')
    git('add', '.')
    git('commit', '-qm', 'locked')
    (main / 'pyproject.toml').write_text(project.format('2.0'))
    git('commit', '-qam', 'the lock left behind')
    steps = []
    monkeypatch.setattr(job, 'run_job', lambda fields, planned, *_, **__: steps.extend(planned) or 0)
    assert job.main(['setup', 'old', '--from', 'main']) == 2
    said = capsys.readouterr().err
    assert "main's uv.lock is not its pyproject.toml's" in said and '--frozen-lock' in said and not steps
    assert job.main(['setup', 'old', '--from', 'main', '--frozen-lock']) == 0
    assert [step.command[:3] for step in steps if step.name == 'install'] == [['uv', 'sync', '--frozen']]
    steps.clear()
    assert job.main(['setup', 'good', '--from', 'main~1']) == 0 and steps


def test_the_record_keeps_every_job_and_says_how_long_each_number_waited(tmp_path):
    """A wait counts from when the job could start: its join, or the end of the last job it was behind."""
    assert q.what(['.venv/bin/triforce', '--models-dir', 'm', 'eval-chain', '--runs', '5']) == 'triforce eval-chain'
    assert q.what(['/x/.venv/bin/python', 'scripts/full_runs.py', 'runs250', '--out', 'o']) == \
        'python scripts/full_runs.py runs250'
    assert q.what(['python', '-m', 'pytest', '-q', 'tests', ';', 'cargo', 'test', '--release']) == 'pytest ; cargo test'
    con = q.connect(tmp_path)
    try:
        for priority, ready, started, ended in ((1, None, 5, 15), (1, None, 25, 26), (2, 600, 700, 4000),
                                                (2, None, None, 50)):         # the last was stopped while it waited
            con.execute("INSERT INTO jobs (status, priority, queued_ts, ready_ts, admitted_ts, finished_ts) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        ('completed' if started else 'interrupted', priority, NOW, ready and NOW + ready,
                         started and NOW + started, NOW + ended))
        con.execute("INSERT INTO jobs (status, priority, queued_ts) VALUES ('running', 2, ?)", (NOW,))
        rows = q.past(con)
    finally:
        con.close()
    assert [(row['waited'], row['ran']) for row in rows] == [(5, 10), (25, 1), (100, 3300), (None, None)]
    assert q.waits_by_number(rows) == [
        {'priority': 1, 'jobs': 2, 'median': 15, 'most': 25, 'longest': 25, 'job': 2},
        {'priority': 2, 'jobs': 1, 'median': 100, 'most': 100, 'longest': 100, 'job': 3}]


def ended(con, key: str, peak, status='completed', vram=None, iterations=None, short=None):
    con.execute("INSERT INTO jobs (status, priority, admitted_ts, vram_key, gpu_peak_mb, vram, card_short_mb, speed) "
                "VALUES (?, 2, 1, ?, ?, ?, ?, ?)",
                (status, key, peak, vram, short, None if iterations is None else json.dumps({'iterations': iterations})))


def test_a_setups_need_is_the_most_its_last_runs_took_and_no_other_setup_answers(tmp_path):
    """With headroom, in tenths of a gigabyte; never more than a run had asked for and lived with, so the number does
    not climb from run to run; a run that shows nothing (failed, over its budget, stopped before it had settled, not
    measured) says nothing; a setup that used no card needs none."""
    con = q.connect(tmp_path)
    try:
        assert q.recorded_need(con, 'a', 19456.0) is None
        ended(con, 'a', 6000.0)
        need, ids = q.recorded_need(con, 'a', 19456.0)
        assert need == pytest.approx(62 * 102.4) and ids == [1]                 # 6300 MB -> 6.2 GB
        ended(con, 'a', 6300.0, vram=need)                                      # filled its cache to the limit
        assert q.recorded_need(con, 'a', 19456.0)[0] == pytest.approx(need)
        for status, iterations in (('failed', 90), (q.OVER_BUDGET, 90), ('timeout', 2), ('interrupted', None)):
            ended(con, 'a', 9000.0, status, iterations=iterations)
        ended(con, 'a', None)
        assert q.recorded_need(con, 'a', 19456.0) == (pytest.approx(need), [2, 1])
        ended(con, 'a', 7000.0, 'timeout', iterations=3)                        # measured for a minute or two
        assert q.recorded_need(con, 'a', 19456.0)[0] == pytest.approx(72 * 102.4)
        assert q.recorded_need(con, 'b', 19456.0) is None
        ended(con, 'b', 0.0)
        assert q.recorded_need(con, 'b', 19456.0)[0] == 0
        # A batch holds itself to nothing: what it took beyond its first guess counts.
        ended(con, 'c', 3000.0, vram=1536.0)
        assert q.recorded_need(con, 'c', 19456.0)[0] >= 3256
        # A training that had no room for its rows is given it next time, where there can be that much.
        ended(con, 'd', 5000.0, vram=5100.0, short=3000.0)
        assert 8100 <= q.recorded_need(con, 'd', 19456.0)[0] < 8210
        assert q.recorded_need(con, 'd', 8000.0)[0] < 5210
        # What a refusal says of a run stopped too early.
        assert q.unsettled(con, 'a') is None
        ended(con, 'e', 5000.0, 'timeout', iterations=2)
        assert q.recorded_need(con, 'e', 19456.0) is None and q.unsettled(con, 'e')[1] == 2
    finally:
        con.close()


def test_a_training_without_a_known_need_is_refused_and_says_how_to_measure_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(tmp_path))
    monkeypatch.delenv(jobs.JOB_ID_ENV, raising=False)
    queued = []
    monkeypatch.setattr(job, 'run_job', lambda fields, *_, **__: queued.append(fields) or 0)
    head = ['run', '--agent', 'A', '--task', 'T', '--subtask', 's', '--desc', 'x', '--timeout', '1h']
    training = ['--', 'bash', '-c', 'python -m triforce.lab.train --name x']
    assert job.main([*head, *training]) == 2
    said = capsys.readouterr().err
    assert '--timeout 4m --vram 14G' in said and not queued
    assert job.main([*head, '--vram', '20G', *training]) == 2 and 'could never start' in capsys.readouterr().err
    assert job.main([*head, '--vram', '6.5G', *training]) == 0
    assert (queued[-1]['vram'], queued[-1]['kind']) == (6.5 * 1024, 'train')
    con = q.connect(tmp_path)
    ended(con, queued[-1]['vram_key'], 5000.0)                  # the same command on the same commit, run once
    con.close()
    assert job.main([*head, *training]) == 0
    assert queued[-1]['vram'] == pytest.approx(52 * 102.4) and '#1' in capsys.readouterr().err
    assert job.main([*head, '--', 'bash', '-c', 'true']) == 0 and queued[-1]['vram'] is None    # no card, no question
    # A tool of this code answers with its setup, or that it uses no card; an older checkout's doesn't say.
    monkeypatch.setattr(job, 'tool_of', lambda *_: ('train', tmp_path))
    for card, code in (({'card': None}, 0), ({'card': {'key': 'k', 'first': None}}, 2), ({}, 2),
                       ({'card': {'key': 'k', 'first': 1536.0}}, 0)):
        monkeypatch.setattr(job, 'ask_work', lambda *_, card=card: {'kind': 'train', 'work': {}, **card})
        assert job.main([*head, '--', 'triforce', 'train', '--device', 'cpu']) == code, card
    assert (queued[-2]['vram'], queued[-1]['vram']) == (None, 1536.0)


def test_who_may_use_0_and_how_long_a_1_may_be(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(tmp_path))
    monkeypatch.delenv(jobs.JOB_ID_ENV, raising=False)
    queued = []
    monkeypatch.setattr(job, 'run_job', lambda fields, *_, **__: queued.append(fields) or 0)

    def run(agent: str, priority: str, timeout: str) -> int:
        return job.main(['run', '--agent', agent, '--task', 'T', '--subtask', 's', '--desc', 'x', '--priority',
                         priority, '--timeout', timeout, '--', 'true'])
    assert run('Fresh40', '0', '5m') == 2
    assert 'priority 0 is for the lead and the owner alone (Fresh40 is neither)' in capsys.readouterr().err
    assert run('Fresh40', '1', '31m') == 2
    assert 'priority 1 is for jobs of 30 minutes at most' in capsys.readouterr().err
    assert run('Fresh40', '1', '30m') == run('Lead', '0', '9h') == run('Fresh40', '65535', '9h') == 0
    assert [fields['priority'] for fields in queued] == [1, 0, 65535]
    for bad in ('-1', '65536', '1.5', 'high'):
        with pytest.raises(SystemExit):
            run('Fresh40', bad, '5m')


def unit_starts(started: list, lines: str = ''):
    """A fake ``systemd-run``: records the command and writes ``lines`` into the unit's log (its job joining)."""
    def run(command, **_):
        started.append(command)
        log = Path(next(part.split('file:', 1)[1] for part in command if part.startswith('StandardOutput=file:')))
        log.write_text(lines, encoding='utf-8')
    return run


def test_a_detached_job_is_the_same_command_as_a_user_unit_and_wait_reads_its_end(tmp_path, monkeypatch, capsys):
    """``--detach`` starts the same ``triforce job`` command outside the caller's process tree (a job that waits for
    hours must not die with the shell that queued it), outside the caller's job too (its id is not passed on), and
    returns once the job joined, its id on stdout (Dec 18: a pipeline queued up front names its jobs); ``wait``
    returns the job's own exit code from its output."""
    monkeypatch.setenv('TRIFORCE_QUEUE_DIR', str(tmp_path))
    monkeypatch.setenv(jobs.JOB_ID_ENV, '41')
    monkeypatch.setattr(job.shutil, 'which', lambda name: '/usr/bin/systemd-run')
    started = []
    monkeypatch.setattr(job.subprocess, 'run', unit_starts(started, 'triforce job: #7 A-T-d3 (chain) waits for ...\n'))
    argv = ['run', '--agent', 'A', '--task', 'T', '--subtask', 'd3 1k', '--desc', 'x', '--detach', '--timeout', '5m',
            '--', 'tool', '--detach', 'arg']
    assert job.main(argv) == 0
    (command,) = started
    unit = next(part.split('=', 1)[1] for part in command if part.startswith('--unit='))
    assert unit.startswith('tfjob-A-T-d3-1k-') and f'StandardOutput=file:{tmp_path}/detached/{unit}.log' in command
    tail = command[command.index('triforce.job') + 1:]
    assert command[command.index('triforce.job') - 2:][:2] == ['-P', '-m']      # never the caller's folder's triforce
    assert tail == [arg for arg in argv[:argv.index('--')] if arg != '--detach'] + ['--', 'tool', '--detach', 'arg']
    assert not any(part.startswith(f'--setenv={jobs.JOB_ID_ENV}=') for part in command)
    out = capsys.readouterr()
    assert out.out == '7\n' and 'job #7; output in' in out.err
    assert f'follow it with: triforce job wait {unit}' in out.err
    assert land.DETACHED.search(out.err).group(1) == unit      # `triforce land` follows its jobs by unit

    monkeypatch.setattr(job, 'unit_active', lambda name: False)
    log = tmp_path / 'detached' / f'{unit}.log'
    log.write_text("chain output\ntriforce job: #7 A-T-d3 (chain) failed after 3 minutes (exit 3)\n")
    assert job.main(['wait', unit]) == 3
    log.write_text("chain output, then killed\n")
    assert job.main(['wait', unit]) == 1
    assert job.main(['wait', 'tfjob-no-such']) == 2
    monkeypatch.setattr(job, 'unit_active', lambda name: True)
    monkeypatch.setattr(job, 'WAIT_POLL_SECONDS', 0.01)
    assert job.main(['wait', unit, '--timeout', '1s']) == 124


def test_a_detached_job_that_never_joins_fails_its_caller(tmp_path, monkeypatch, capsys):
    """A unit that ends before its job joins (a tool's argument error) fails the caller at once with the end of its
    log (exit 2); one whose job has not joined in ``DETACH_JOIN_SECONDS`` prints no id and exits
    ``DETACH_LATE_CODE``, so a pipeline under ``set -e`` stops there."""
    monkeypatch.setenv('TRIFORCE_QUEUE_DIR', str(tmp_path))
    monkeypatch.setattr(job.shutil, 'which', lambda name: '/usr/bin/systemd-run')
    monkeypatch.setattr(job, 'DETACH_POLL_SECONDS', 0.01)
    argv = ['run', '--agent', 'A', '--task', 'T', '--subtask', 's', '--desc', 'x', '--detach', '--timeout', '5m', '--',
            'tool']
    monkeypatch.setattr(job.subprocess, 'run', unit_starts([], 'tool: error: unknown --flag\n'))
    monkeypatch.setattr(job, 'unit_active', lambda name: False)
    assert job.main(argv) == 2
    out = capsys.readouterr()
    assert out.out == '' and 'ended before its job joined the line' in out.err and 'unknown --flag' in out.err
    monkeypatch.setattr(job, 'unit_active', lambda name: True)
    monkeypatch.setattr(job, 'DETACH_JOIN_SECONDS', 0.05)
    assert job.main(argv) == job.DETACH_LATE_CODE
    out = capsys.readouterr()
    assert out.out == '' and 'has not joined the line within' in out.err
    assert land.DETACHED.search(out.err).group(1).startswith('tfjob-A-T-s-')     # land follows the unit all the same


def test_a_detached_run_is_refused_before_its_unit_when_the_job_would_refuse_it(tmp_path, monkeypatch, capsys):
    """A ``--desc`` past the limit, a refused command or an ``--after`` the queue can't hold fails the caller (exit 2,
    the reason on stderr) before any unit starts: detached, the job's own refusal reached only the unit's log, and
    the caller saw "detached as" (Nov 27: `judge checkpoints --submit`'s control jobs, 381 characters of desc, would
    never have run)."""
    monkeypatch.setenv('TRIFORCE_QUEUE_DIR', str(tmp_path))
    monkeypatch.setattr(job.shutil, 'which', lambda name: '/usr/bin/systemd-run')
    started = []
    monkeypatch.setattr(job.subprocess, 'run', unit_starts(started, 'triforce job: #1 A-T-s (script) starts\n'))
    head = ['run', '--agent', 'A', '--task', 'T', '--subtask', 's', '--detach', '--timeout', '5m']
    assert job.main([*head, '--desc', 'x' * (job.DESC_LIMIT + 1), '--', 'tool']) == 2
    assert f'at most {job.DESC_LIMIT} characters (this one has {job.DESC_LIMIT + 1})' in capsys.readouterr().err
    assert job.main([*head, '--desc', 'A refused command.', '--', 'nice', 'tool']) == 2
    assert "priority, time limits and the cargo job count are the queue's" in capsys.readouterr().err
    assert job.main(['golden', '--agent', 'A', '--task', 'T', '--timeout', '5m', '--detach', '--desc', 'y' * 200]) == 2
    assert job.main([*head, '--desc', 'After nothing.', '--after', '12', '--', 'tool']) == 2
    assert '--after: the queue has no job #12' in capsys.readouterr().err
    assert job.main([*head, '--desc', 'Ok without after.', '--after-ok', '--', 'tool']) == 2
    assert '--after-ok goes with --after' in capsys.readouterr().err
    assert not started and not (tmp_path / 'detached').exists()
    assert job.main([*head, '--desc', 'x' * job.DESC_LIMIT, '--', 'tool']) == 0 and len(started) == 1


def test_a_generated_description_is_cut_to_the_limit():
    assert job.fit_description('  Measure\nthe d3   segment. ') == 'Measure the d3 segment.'
    cut = job.fit_description('word ' * 60)
    assert len(cut) <= job.DESC_LIMIT and cut.endswith('...') and job.check_description(cut) == cut

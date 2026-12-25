"""The machine's job queue with real processes (``triforce job``, ``triforce.jobqueue``), in a queue of the test's
own: two long jobs run in the regular places and the next waits at no cost until one ends; a short one runs beside
them in the express place; builds and tests have their own two places, first come first served, whatever the jobs
lane holds; a killed wrapper takes its command with it and frees its place; SIGTERM ends a waiting or a running job
``interrupted``; a database locked past the busy timeout ends no wrapper and no job; ``--timeout`` stops a command;
the command runs at the verb's niceness whatever comes after ``--``; ``test --build`` is one entry with both steps;
the tools refuse to run outside the queue without a terminal; and every entry point answers the wrapper's dry call
with its work, having loaded no model, built no pool and written no log folder (Nov 23: 17 chains loading their
teams outside the line held the machine for 25-48 minutes).

Each test's queue runs the default queues' file without its spare queue (``NO_SPARE``): the queues of Nov 23, two
regular places, one express, two tools; these tests are those of Nov 23 unchanged, and pass under it.  The spare
queue's own test writes the default whole.  The load average every wrapper reads is a file of the test's
(``$TRIFORCE_LOADAVG``), never the machine's."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from triforce import jobqueue as q
from triforce import jobs
from triforce.registry import save_checkpoint

from .conftest import ROOT, SEGMENT_STATE, SEGMENT_STOP_STEP, require_state, seeded_network, start_task
from .test_evaluate import SMALL

PYTHON = sys.executable
# The wrapper with a short poll (``q.POLL_SECONDS``) and grace, run as itself; one start a minute in the busy load's
# queues off (``q.BUSY_GAP_SECONDS``: ``test_jobs`` holds it), so these tests start several jobs at once as before.
WRAPPER = r'''
import sys
from triforce import jobqueue, job
jobqueue.POLL_SECONDS = 0.1
jobqueue.BUSY_GAP_SECONDS = 0.0
job.GRACE_SECONDS = 2.0
sys.exit(job.main(sys.argv[1:]))
'''


def environment(queue: Path, **extra) -> dict:
    env = {key: value for key, value in os.environ.items()
           if key not in (jobs.JOB_ID_ENV, jobs.JOB_LABEL_ENV, jobs.JOB_ESTIMATE_ENV)}
    env.update({q.QUEUE_DIR_ENV: str(queue), q.LOADAVG_ENV: str(queue / 'loadavg')}, **extra)
    # A test job's suite plays the store's current team (`test_steps`), and the session's store has none: a models
    # folder set by hand is kept instead (the tests must not differ under `triforce job test` and by hand).
    env.setdefault('TRIFORCE_MODELS_DIR', str(queue))
    return env


# The default queues' file without its spare queue: the queues of Nov 23.
NO_SPARE = '\n\n'.join(block for block in q.DEFAULT_TEXT.split('\n\n') if not block.startswith('- name: spare\n'))


def wait_until(condition, timeout: float, what: str):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.05)
    pytest.fail(f"timed out waiting for {what}")


def niceness(pid: int) -> int:
    return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[16])


def cpu_seconds(pid: int) -> float:
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf('SC_CLK_TCK')


class Queue:
    """A queue folder and the wrappers started into it."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.started: list = []

    def start(self, *args: str, cwd: Path = ROOT, prelude: str = '', **env) -> subprocess.Popen:
        """``triforce job ARGS`` as the test's wrapper (``WRAPPER``), after ``prelude`` (more settings of its own)."""
        out = self.folder / f'out-{len(self.started)}.txt'
        with open(out, 'w', encoding='utf-8') as file:
            process = subprocess.Popen([PYTHON, '-c', prelude + WRAPPER, *args], stdout=file,  # pylint: disable=consider-using-with
                                       stderr=subprocess.STDOUT, cwd=cwd, env=environment(self.folder, **env))
        process.out = out
        self.started.append(process)
        return process

    def run(self, name: str, *command: str, timeout: str = '1h', extra=(), prelude: str = '') -> subprocess.Popen:
        """``triforce job run`` of ``command`` (a script: ``--timeout`` is its estimate)."""
        return self.start('run', '--agent', 'tester', '--task', 'queue', '--subtask', name, '--desc',
                          f'The {name} job.', '--timeout', timeout, *extra, '--', *command, prelude=prelude)

    def rows(self) -> list[dict]:
        con = q.connect(self.folder)
        try:
            return q.read_jobs(con)
        finally:
            con.close()

    def row(self, subtask: str) -> dict:
        (row,) = [row for row in self.rows() if row['subtask'] == subtask] or [None]
        return row

    def status(self, subtask: str):
        row = self.row(subtask)
        return None if row is None else row['status']

    def close(self):
        for process in self.started:
            if process.poll() is None:
                process.kill()
            process.wait()

    def set_load(self, value: float):
        """The load average the wrappers read (``$TRIFORCE_LOADAVG``), and the shared reading made a minute old so
        the next turn reads it."""
        (self.folder / 'loadavg').write_text(f'{value:.2f} 1.00 1.00 2/900 4242\n', encoding='utf-8')
        con = q.connect(self.folder)
        try:
            con.execute("UPDATE settings SET ts = 0 WHERE key = 'load'")
        finally:
            con.close()


@pytest.fixture
def queue(tmp_path):
    line = Queue(tmp_path / 'queue')
    line.folder.mkdir()
    q.config_path(line.folder).write_text(NO_SPARE, encoding='utf-8')
    line.set_load(3.0)
    yield line
    line.close()


def sleeper(seconds: float = 600) -> list[str]:
    return [PYTHON, '-c', f'import time; time.sleep({seconds})']


def test_two_long_jobs_run_and_the_next_waits_for_one_of_them_at_no_cost(queue):
    first, second = queue.run('a', *sleeper()), queue.run('b', *sleeper())
    wait_until(lambda: queue.status('a') == queue.status('b') == 'running', 30, "two running")
    third = queue.run('c', *sleeper(0))
    wait_until(lambda: queue.status('c') == 'queued' and 'waits for a place' in third.out.read_text(), 30, "c waits")
    assert {queue.row('a')['place'], queue.row('b')['place']} == {'regular-1', 'regular-2'}
    assert '2 jobs are running' in third.out.read_text()
    before = cpu_seconds(third.pid)
    time.sleep(3)
    assert cpu_seconds(third.pid) - before < 0.3          # a 10x faster poll than the real one, still near 0
    first.send_signal(signal.SIGTERM)
    assert first.wait(timeout=60) == 128 + signal.SIGTERM
    assert queue.status('a') == 'interrupted'
    assert third.wait(timeout=60) == 0
    assert queue.row('c')['place'] in ('regular-1', 'regular-2') and queue.status('c') == 'completed'
    second.kill()


def test_a_job_moved_to_the_top_starts_before_the_ones_it_passed(queue):
    """The owner's move (``triforce job top ID``): the places full, three short jobs waiting in join order; the third
    is moved to the top and, when a place frees, starts before the second (and the first); ``job top`` prints the
    line as it now stands, ``job list`` marks it, and a running job can't be moved (the error says its status)."""
    queue.run('a', *sleeper())
    queue.run('b', *sleeper())
    queue.run('express', *sleeper(), timeout='5m')
    wait_until(lambda: sum(row['status'] == 'running' for row in queue.rows()) == 3, 60, "the places full")
    waiting = []
    for name in ('c1', 'c2', 'c3'):          # long estimates: regular places only, in join order
        waiting.append(queue.run(name, *sleeper(0.5)))
        wait_until(lambda name=name: queue.status(name) == 'queued', 60, f"{name} waiting")
    third = queue.row('c3')
    moved = subprocess.run([PYTHON, '-c', WRAPPER, 'top', str(third['id'])], capture_output=True, text=True,
                           env=environment(queue.folder), cwd=ROOT, check=False)
    assert moved.returncode == 0, moved.stderr
    lines = moved.stdout.splitlines()
    assert lines[0].startswith(f"#{third['id']} tester-queue-c3 moved to the top of the jobs line")
    assert [line.split()[1] for line in lines[1:]] == [f"#{queue.row(name)['id']}" for name in ('c3', 'c1', 'c2')]
    assert q.MOVED_MARK in lines[1]
    listing = subprocess.run([PYTHON, '-m', 'triforce.cli', 'job', 'list'], capture_output=True, text=True,
                             env=environment(queue.folder), cwd=ROOT, check=True).stdout
    assert listing.count(q.MOVED_MARK) == 1
    running = queue.row('a')
    refused = subprocess.run([PYTHON, '-c', WRAPPER, 'top', str(running['id'])], capture_output=True, text=True,
                             env=environment(queue.folder), cwd=ROOT, check=False)
    assert refused.returncode == 2 and f"job #{running['id']} is running, not waiting" in refused.stderr
    queue.started[0].send_signal(signal.SIGTERM)                    # 'a' ends: one regular place frees
    wait_until(lambda: queue.status('c3') in ('running', 'completed'), 60, "c3 starts")
    assert queue.status('c2') == 'queued' and queue.status('c1') == 'queued'
    queue.started[1].send_signal(signal.SIGTERM)                    # then 'b': the rest in their own order
    for process in waiting:
        assert process.wait(timeout=60) == 0
    started = {name: queue.row(name)['admitted_ts'] for name in ('c1', 'c2', 'c3')}
    assert started['c3'] < started['c1'] < started['c2']
    assert queue.row('c3')['moved_ts'] is not None and queue.row('c1')['moved_ts'] is None
    con = q.connect(queue.folder)
    try:
        history = {row['job']: row['moved'] for row in con.execute("SELECT job, moved FROM history")}
    finally:
        con.close()
    assert history[third['id']] == 1 and history[queue.row('c1')['id']] == 0


def test_a_short_job_runs_beside_two_long_ones_in_the_express_place(queue):
    queue.run('a', *sleeper())
    queue.run('b', *sleeper())
    wait_until(lambda: queue.status('a') == queue.status('b') == 'running', 30, "two running")
    short = queue.run('short', *sleeper(0), timeout='5m')
    assert short.wait(timeout=60) == 0
    assert queue.row('short')['place'] == 'express-1'
    express = queue.run('asked', *sleeper(0), timeout='2h', extra=('--express',))
    assert express.wait(timeout=60) == 0 and queue.row('asked')['place'] == 'express-1'


def test_six_jobs_at_once_one_per_place_the_rest_wait(queue):
    for name in 'abcdef':
        queue.run(name, *sleeper())
    wait_until(lambda: sum(queue.status(n) == 'running' for n in 'abcdef') == 2, 60, "two running")
    time.sleep(1)
    rows = queue.rows()
    assert sorted(row['place'] for row in rows if row['status'] == 'running') == ['regular-1', 'regular-2']
    assert sum(row['status'] == 'queued' for row in rows) == 4


def test_the_spare_place_opens_at_or_under_its_load_line_and_an_edit_of_the_file_counts_without_a_restart(queue):
    """The default file whole (its spare queue: one place while the load average is at or under 15).  Under a load
    of 22.4 two long jobs run in the regular places and the third waits, saying why in the owner's terms; once the
    shared reading says 3.0 it starts in the spare place.  An edit of the file counts at the waiting wrappers' next
    check, nothing restarted: a fourth job starts in a third regular place once the file has one; a refused edit
    leaves that in force and the waiting job says why at once."""
    path = q.config_path(queue.folder)
    path.write_text(q.DEFAULT_TEXT, encoding='utf-8')
    queue.set_load(22.4)
    queue.run('a', *sleeper())
    queue.run('b', *sleeper())
    wait_until(lambda: queue.status('a') == queue.status('b') == 'running', 60, "two running")
    third = queue.run('c', *sleeper())
    wait_until(lambda: 'spare is closed' in third.out.read_text(), 60, "c says why it waits")
    assert ('waits for a place in regular (2 of 2 running); spare is closed: load 22.4 above 15; estimated 1 hour; '
            '2 jobs are running') in third.out.read_text()
    assert queue.status('c') == 'queued'
    queue.set_load(3.0)
    wait_until(lambda: queue.status('c') == 'running', 60, "c in the spare place")
    assert queue.row('c')['place'] == 'spare-1'
    fourth = queue.run('d', *sleeper())
    wait_until(lambda: queue.status('d') == 'queued' and 'waits for a place' in fourth.out.read_text(), 60, "d waits")
    path.write_text(q.DEFAULT_TEXT.replace('- name: regular\n  max-parallel: 2', '- name: regular\n  max-parallel: 3'),
                    encoding='utf-8')
    wait_until(lambda: queue.status('d') == 'running', 60, "d in a third regular place")
    assert queue.row('d')['place'] == 'regular-3'
    fifth = queue.run('e', *sleeper())
    wait_until(lambda: queue.status('e') == 'queued' and 'waits for a place' in fifth.out.read_text(), 60, "e waits")
    path.write_text('- name: regular\n  max-parallel: 9\n', encoding='utf-8')
    wait_until(lambda: f'{path} is ignored (line 2: max-parallel 9' in fifth.out.read_text(), 60, "e says why")
    assert queue.status('e') == 'queued'
    assert 'the configuration last in force stays' in fifth.out.read_text()


def test_builds_and_tests_have_two_places_of_their_own(queue, tmp_path):
    checkout = fake_checkout(tmp_path, build_seconds=600)
    for name in 'ab':
        queue.run(name, *sleeper())
    queue.run('express', *sleeper(), timeout='5m')
    wait_until(lambda: sum(row['status'] == 'running' for row in queue.rows()) == 3, 60, "the jobs lane full")
    builds = []
    for i in range(3):          # one after another: first come, first served
        builds.append(queue.start('build', '--agent', f'b{i}', '--task', 'build', cwd=checkout))
        wait_until(lambda i=i: any(row['agent'] == f'b{i}' for row in queue.rows()), 60, f"b{i} in line")
    wait_until(lambda: sum(row['status'] == 'running' and row['lane'] == q.TOOLS_LANE for row in queue.rows()) == 2,
               60, "two builds running")
    time.sleep(1)
    tools = [row for row in queue.rows() if row['lane'] == q.TOOLS_LANE]
    assert sorted(row['place'] for row in tools if row['status'] == 'running') == ['tools-1', 'tools-2']
    assert [row['agent'] for row in tools if row['status'] == 'queued'] == ['b2']    # first come, first served
    builds[0].send_signal(signal.SIGTERM)
    wait_until(lambda: [row['status'] for row in queue.rows() if row['agent'] == 'b2'] == ['running'], 60, "b2")


def fake_checkout(tmp_path: Path, build_seconds: float = 0) -> Path:
    """A git checkout whose ``.venv`` has a ``maturin`` that records its niceness and cargo job count and leaves a
    module the build's stamp records (``triforce.build``), and a ``python`` whose test suite records its niceness."""
    root = tmp_path / 'checkout'
    (root / '.venv' / 'bin').mkdir(parents=True)
    (root / 'triforce').mkdir()
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    maturin = root / '.venv' / 'bin' / 'maturin'
    maturin.write_text(f"#!/bin/sh\necho \"build nice $(cut -d' ' -f19 /proc/$$/stat) jobs $CARGO_BUILD_JOBS\" "
                       f">> {root / 'record.txt'}\nsleep {build_seconds}\necho module > "
                       f"{root / 'triforce' / '_native.abi3.so'}\n")
    maturin.chmod(0o755)
    python = root / '.venv' / 'bin' / 'python'
    python.write_text(f'#!/bin/sh\nexec {PYTHON} "$@"\n')
    python.chmod(0o755)
    (root / 'tests').mkdir()
    (root / 'tests' / 'test_record.py').write_text(
        "import os\n\ndef test_record():\n"
        f"    with open({str(root / 'record.txt')!r}, 'a') as file:\n"
        "        file.write(f'test nice {os.nice(0)} jobs {os.environ.get(\"CARGO_BUILD_JOBS\")}\\n')\n")
    return root


def test_test_with_build_is_one_entry_with_both_steps_at_nice_10(queue, tmp_path):
    checkout = fake_checkout(tmp_path)
    process = queue.start('test', 'python', '--agent', 'tester', '--task', 'suite', '--build', cwd=checkout)
    assert process.wait(timeout=120) == 0, process.out.read_text()
    (row,) = queue.rows()
    assert row['verb'] == 'test' and row['lane'] == q.TOOLS_LANE and row['status'] == 'completed'
    assert row['steps'] == [{'name': 'build', 'status': 'completed'}, {'name': 'stamp', 'status': 'completed'},
                            {'name': 'test python', 'status': 'completed'}]
    assert json.loads((checkout / 'triforce' / '_native.build.json').read_text())['module'] == '_native.abi3.so'
    assert (checkout / 'record.txt').read_text().splitlines() == ['build nice 10 jobs 4', 'test nice 10 jobs 4']


def test_run_runs_its_command_at_nice_15_and_nothing_after_the_dashes_changes_it(queue, tmp_path):
    record = tmp_path / 'nice.txt'
    process = queue.run('nice', PYTHON, '-c', f"import os; open({str(record)!r}, 'w').write(str(os.nice(0)))")
    assert process.wait(timeout=60) == 0
    assert record.read_text() == str(max(15, os.nice(0)))
    for refused in (['nice', '-n', '0', 'true'], ['ionice', '-c3', 'true'], ['timeout', '5', 'true'],
                    ['env', 'CARGO_BUILD_JOBS=20', 'true']):
        process = queue.run('refused', *refused)
        assert process.wait(timeout=60) == 2
        assert "after --: priority, time limits and the cargo job count are the queue's" in process.out.read_text()
    assert [row['subtask'] for row in queue.rows()] == ['nice']


@pytest.mark.parametrize('args, message', [
    (['--subtask', 's', '--timeout', '1m'], '--desc'),
    (['--subtask', 's', '--desc', '', '--timeout', '1m'], '--desc is required'),
    (['--subtask', 's', '--desc', 'x' * 121, '--timeout', '1m'], 'at most 120 characters'),
    (['--subtask', 's', '--desc', 'two\nlines', '--timeout', '1m'], 'at most 120 characters'),
    (['--desc', 'No subtask.', '--timeout', '1m'], '--subtask'),
    (['--subtask', 's', '--desc', 'No duration.'], 'give --timeout'),
])
def test_run_requires_its_parameters(queue, args, message):
    process = queue.start('run', '--agent', 'tester', '--task', 'queue', *args, '--', 'true')
    assert process.wait(timeout=60) == 2
    assert message in process.out.read_text()
    assert not queue.rows()


def test_timeout_stops_the_command_and_the_job_ends_timeout(queue):
    process = queue.run('slow', *sleeper(), timeout='1s')
    assert process.wait(timeout=60) == 124
    assert queue.status('slow') == 'timeout'


def test_a_killed_wrapper_takes_its_command_with_it_and_frees_its_place(queue, tmp_path):
    pid_file = tmp_path / 'child.pid'
    process = queue.run('killed', PYTHON, '-c',
                        f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(600)")
    wait_until(lambda: pid_file.exists() and pid_file.read_text(), 30, "the command")
    child = int(pid_file.read_text())
    process.kill()
    process.wait()
    wait_until(lambda: dead_or_zombie(child), 30, "the command to die")
    after = queue.run('after', *sleeper(0), timeout='2h')
    assert after.wait(timeout=60) == 0
    assert queue.status('killed') == 'dead'


def dead_or_zombie(pid: int) -> bool:
    """Whether the process is gone or a zombie. It can vanish between two reads of /proc (FileNotFoundError), or
    between opening its stat and reading it, which the kernel answers with ESRCH (ProcessLookupError: job #2666, 7 of
    81 runs at load 47); both count as gone."""
    try:
        return 'Z' in Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return True


def test_sigterm_while_waiting_ends_the_job_interrupted(queue):
    queue.run('a', *sleeper())
    queue.run('b', *sleeper())
    wait_until(lambda: queue.status('a') == queue.status('b') == 'running', 30, "two running")
    waiting = queue.run('c', *sleeper())
    wait_until(lambda: queue.status('c') == 'queued', 30, "c queued")
    waiting.send_signal(signal.SIGTERM)
    assert waiting.wait(timeout=60) == 128 + signal.SIGTERM
    assert queue.status('c') == 'interrupted'


# The busy timeout of the wrappers of the locked database's test: a fifth of a second, not the minute of the real one.
SHORT_BUSY = "from triforce import jobqueue\njobqueue.BUSY_SECONDS = 0.2\n"


def test_a_database_locked_past_the_busy_timeout_ends_no_waiting_wrapper_and_no_job(queue):
    """Nov 30, 01:09-01:11: the weekly fstrim stalled the disk for 2m17s, a commit waiting on it held queue.db's
    write lock past the 60 s busy timeout, and five waiting wrappers died of "database is locked" (their jobs
    ``dead``).  Here another connection holds the lock 15 times the wrappers' busy timeout: the waiting wrapper says
    so and waits on, a running job stopped meanwhile records its end once the lock is free, ``triforce job list``
    answers then, and the waiting job starts in the freed place."""
    first, second = queue.run('a', *sleeper(), prelude=SHORT_BUSY), queue.run('b', *sleeper(), prelude=SHORT_BUSY)
    wait_until(lambda: queue.status('a') == queue.status('b') == 'running', 30, "two running")
    waiting = queue.run('c', *sleeper(0), prelude=SHORT_BUSY)
    wait_until(lambda: queue.status('c') == 'queued' and 'waits for a place' in waiting.out.read_text(), 30, "c waits")
    holder = q.connect(queue.folder)
    holder.execute('BEGIN IMMEDIATE')
    try:
        first.send_signal(signal.SIGTERM)
        listing = queue.start('list', prelude=SHORT_BUSY)
        wait_until(lambda: "the queue's database is locked" in waiting.out.read_text(), 30, "c to hear of the lock")
        time.sleep(3.0)
        assert waiting.poll() is None and first.poll() is None and listing.poll() is None
        assert "the queue's database is locked" in first.out.read_text()
    finally:
        holder.execute('COMMIT')
        holder.close()
    assert first.wait(timeout=60) == 128 + signal.SIGTERM
    assert queue.status('a') == 'interrupted'
    assert listing.wait(timeout=60) == 0 and 'Sub-task: c' in listing.out.read_text()
    assert waiting.wait(timeout=60) == 0, waiting.out.read_text()
    assert queue.status('c') == 'completed' and 'free again' in waiting.out.read_text()
    second.kill()


def test_progress_from_inside_a_job_and_the_listing(queue):
    script = (f"import subprocess, sys; subprocess.run([sys.executable, '-m', 'triforce.cli', 'job', 'progress', "
              f"'3', '10', '--unit', 'files'], check=True)")
    process = queue.run('progress', PYTHON, '-c', script)
    assert process.wait(timeout=120) == 0, process.out.read_text()
    report = queue.row('progress')['progress']['files']
    assert (report['done'], report['total'], report['unit']) == (3, 10, 'files')
    listing = subprocess.run([PYTHON, '-m', 'triforce.cli', 'job', 'list'], capture_output=True, text=True,
                             env=environment(queue.folder), check=True).stdout
    assert 'Agent: tester   Task: queue   Sub-task: progress' in listing and 'The progress job.' in listing
    assert '3/10 files' in listing


# ------------------------------------------------------------------------------------------------- enforcement

def test_a_tool_refuses_to_run_outside_the_queue_without_a_terminal():
    code = "from triforce import jobs; jobs.require_job(); print('ran')"
    env = environment(Path('/nonexistent'))
    refused = subprocess.run([PYTHON, '-c', code], capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL,
                             check=False)
    assert refused.returncode == 2 and 'ran' not in refused.stdout
    assert 'triforce job run --agent AGENT --task TASK --subtask SUBTASK' in refused.stderr
    inside = subprocess.run([PYTHON, '-c', code], capture_output=True, text=True, env={**env, jobs.JOB_ID_ENV: '7'},
                            stdin=subprocess.DEVNULL, check=True)
    assert inside.stdout.strip() == 'ran'
    if shutil.which('script') is None:
        pytest.skip("no script(1) for a terminal")
    attended = subprocess.run(['script', '-qec', f'{PYTHON} -c "{code}"', '/dev/null'], capture_output=True,
                              text=True, env=env, stdin=subprocess.DEVNULL, check=False)
    assert attended.returncode == 0 and 'ran' in attended.stdout


def test_an_old_versions_queue_code_is_switched_off_under_the_wrapper(queue, tmp_path):
    record = tmp_path / 'env.json'
    script = (f"import json, os; json.dump({{k: os.environ.get(k) for k in ('TRIFORCE_NO_WAIT', "
              f"'TRIFORCE_JOB_ID', 'TRIFORCE_JOB_LABEL')}}, open({str(record)!r}, 'w'))")
    assert queue.run('old', PYTHON, '-c', script).wait(timeout=60) == 0
    seen = json.loads(record.read_text())
    assert seen == {'TRIFORCE_NO_WAIT': '1', 'TRIFORCE_JOB_ID': str(queue.row('old')['id']),
                    'TRIFORCE_JOB_LABEL': 'tester-queue-old'}


# ------------------------------------------------------------------------------- the entry points' dry calls

# An entry point run as itself, with every model load, served network and pool marked in a file (the dry call must
# make none: it ends at ``jobs.announce``, before anything loads).
RUN = r'''
import os, runpy, sys
from triforce import _native, registry
from triforce.nets import serve
def mark(what, inner):
    def wrapper(*args, **kwargs):
        with open(os.environ['TEST_LOAD_MARK'], 'a', encoding='utf-8') as file:
            file.write(what + '\n')
        return inner(*args, **kwargs)
    return wrapper
registry.load_model = mark('load_model', registry.load_model)
serve.Server.policy = mark('serve', serve.Server.policy)
_native.EnvPool = mark('EnvPool', _native.EnvPool)
target = sys.argv[1]
sys.argv = sys.argv[1:]
if target.endswith('.py'):
    runpy.run_path(target, run_name='__main__')
else:
    runpy.run_module(target, run_name='__main__', alter_sys=True)
'''

ENTRY_POINTS = {'evaluate': ('eval', {'eval_episodes'}), 'eval-chain': ('chain', {'chain_steps', 'chains'}),
                'eval-batch': ('batch', {'eval_episodes'}), 'train': ('train', {'train_steps'}),
                'round': ('round', {'train_steps', 'eval_episodes'})}


@pytest.fixture
def commands(tmp_path, states_dir, scripted_models):
    """The cheapest real invocation of each entry point (module or script, arguments)."""
    models = tmp_path / 'models'
    checkpoint = save_checkpoint('ow-start', 'q', seeded_network(1, SMALL), root=models)
    config = tmp_path / 'short.yaml'
    config.write_text("name: ow-start\nrooms: ['(0, 0x77)', '(0, 0x77, cave)', '(0, 0x39)']\n"
                      "start_states: ['start']\nsuccess: [exit-correct]\nmax_steps: 1\n")
    evaluate = ['--specialist', str(config), '--checkpoint', str(checkpoint), '--episodes-per-state', '1',
                '--parallel', '1']
    return {
        'evaluate': ['triforce.evaluate', *evaluate, '--output', str(tmp_path / 'eval.json')],
        'eval-chain': ['triforce.cli', '--models-dir', str(scripted_models), 'eval-chain', '--route', 'd2first',
                       '--from', str(require_state(SEGMENT_STATE)), '--stop-at', f'step:{SEGMENT_STOP_STEP}',
                       '--runs', '1', '--parallel', '1', '--output', str(tmp_path / 'chain.jsonl')],
        'eval-batch': ['triforce.eval_batch', 'qbatch', '--parallel', '1', '--evaluate',
                       ' '.join(['e:', *evaluate, '--output', str(tmp_path / 'batch-eval.json')])],
        'train': ['triforce.train', '--specialist', start_task(), '--states-dir', str(states_dir), '--models-dir',
                  str(models), '--device', 'cpu', '--parallel', '1', '--steps-per-update', '16', '--iterations', '1',
                  '--no-curriculum', '--run-id', 'q'],
        'round': [str(ROOT / 'scripts' / 'train_round.py'), '--round', 'rq', '--specialists', 'ow-start',
                  '--models-dir', str(models), '--steps', '16', '--steps-per-update', '16', '--parallel', '1',
                  '--device', 'cpu', '--chain-runs', '0', '--episodes-per-state', '1'],
    }


@pytest.mark.parametrize('name', ENTRY_POINTS)
def test_an_entry_point_answers_the_dry_call_with_its_work_having_loaded_nothing(name, commands, tmp_path,
                                                                                    states_dir):
    answer, marks, logs = tmp_path / 'work.json', tmp_path / 'marks.txt', tmp_path / 'logs'
    env = environment(tmp_path / 'queue', TEST_LOAD_MARK=str(marks), TRIFORCE_LOGS_DIR=str(logs),
                      TRIFORCE_STATES_DIR=str(states_dir), **{jobs.JOB_ESTIMATE_ENV: str(answer)})
    done = subprocess.run([PYTHON, '-c', RUN, *commands[name]], capture_output=True, text=True, env=env, cwd=ROOT,
                          check=False, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr
    kind, units = ENTRY_POINTS[name]
    work = json.loads(answer.read_text())
    assert work['kind'] == kind and set(work['work']) == units
    assert all(v > 0 for unit, v in work['work'].items() if unit != 'chains')
    assert all(chain['shape'] and chain['runs'] > 0 for chain in work['work'].get('chains', []))
    assert not marks.exists(), marks.read_text()
    assert not logs.exists() or not any(logs.iterdir())


def test_the_wrapper_estimates_a_tool_from_its_dry_call_and_an_argument_error_fails_before_any_wait(queue,
                                                                                                     commands):
    process = queue.start('run', '--agent', 'tester', '--task', 'queue', '--subtask', 'bad', '--desc', 'A bad chain.',
                          '--', PYTHON, '-m', 'triforce.cli', 'eval-chain', '--route', 'd2first', '--from',
                          'no-such-state', '--runs', '1')
    assert process.wait(timeout=600) == 2
    assert not queue.rows()
    chain = commands['eval-chain']
    process = queue.start('run', '--agent', 'tester', '--task', 'queue', '--subtask', 'chain', '--desc',
                          'A tiny chain.', '--', PYTHON, '-m', *chain, TRIFORCE_LOGS_DIR=str(queue.folder / 'logs'))
    assert process.wait(timeout=600) == 0, process.out.read_text()
    row = queue.row('chain')
    assert row['kind'] == 'chain' and set(row['work']) == {'chain_steps', 'chains'} and row['estimate'] is not None
    assert row['log_dir'] and Path(row['log_dir']).name.endswith('_tester-queue-chain')
    assert row['progress']['runs']['done'] == 1


def test_sigterm_reaches_the_command_and_one_that_ignores_it_is_killed_after_the_grace(queue, tmp_path):
    """A stop is passed to the command's group; a command that ignores SIGTERM is killed ``GRACE_SECONDS`` later
    (the wrapper never waits for it for good), and the job ends ``interrupted``."""
    ready = tmp_path / 'ready'
    stubborn = queue.run('stubborn', PYTHON, '-c',
                         "import signal, time, sys; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                         f"open({str(ready)!r}, 'w').write('x'); time.sleep(600)")
    wait_until(ready.exists, 30, "the command")
    started = time.monotonic()
    stubborn.send_signal(signal.SIGTERM)
    assert stubborn.wait(timeout=60) != 0
    assert 1.5 <= time.monotonic() - started < 30          # the grace (2 s here), then SIGKILL
    assert queue.status('stubborn') == 'interrupted'
    polite = queue.run('polite', *sleeper())
    wait_until(lambda: queue.status('polite') == 'running', 30, "the command")
    polite.send_signal(signal.SIGTERM)
    assert polite.wait(timeout=60) == 128 + signal.SIGTERM
    assert queue.status('polite') == 'interrupted'


def test_every_suite_of_test_all_runs_whatever_the_one_before_did(queue, tmp_path):
    """``test all``'s suites are one entry whose steps all run (a failing suite does not hide the next); the exit
    code is the first failure's.  A fake checkout: its python suite fails, its asm tests and check pass, cargo is
    missing (127)."""
    repo = tmp_path / 'repo'
    (repo / 'tests').mkdir(parents=True)
    (repo / 'zelda-asm' / 'tools').mkdir(parents=True)
    (repo / '.git').mkdir()
    (repo / 'tests' / 'test_bad.py').write_text("def test_bad():\n    assert False\n")
    (repo / 'zelda-asm' / 'tools' / 'test_ok.py').write_text("def test_ok():\n    pass\n")
    (repo / 'zelda-asm' / 'tools' / 'asm.py').write_text("print('check: ok')\n")
    process = queue.start('test', 'all', '--agent', 'tester', '--task', 'suites', cwd=repo, PATH='/nonexistent')
    assert process.wait(timeout=120) == 1
    row = queue.row('all')
    assert [(step['name'], step['status']) for step in row['steps']] == [
        ('test python', 'failed'), ('test asm', 'completed'), ('asm check', 'completed'), ('test rust', 'failed')]
    assert row['status'] == 'failed' and row['exit_code'] == 1
    shown = process.out.read_text()            # each suite's output whole, in order, under its own line
    marks = [shown.index(f'--- {name}: exit {code} ---') for name, code in (
        ('test python', 1), ('test asm', 0), ('asm check', 0), ('test rust', 127))]
    assert marks == sorted(marks) and 'check: ok' in shown[marks[2]:marks[3]] and '1 failed' in shown[marks[0]:marks[1]]


def test_steps_marked_together_run_at_the_same_time(queue, tmp_path):
    """The suites of a test job run side by side (the Python suite is one process on one core for minutes): each of
    two suites passes only when it sees the other running."""
    repo = tmp_path / 'repo'
    for folder in ('tests', 'zelda-asm/tools'):
        (repo / folder).mkdir(parents=True)
    (repo / '.git').mkdir()
    # Each marks that it runs, then waits for the other's mark: one after the other, the first would never see it.
    meet = ("import pathlib, time\n\ndef meet(mine, other):\n    pathlib.Path({0!r}, mine).touch()\n"
            "    until = time.monotonic() + 60\n    while not pathlib.Path({0!r}, other).exists():\n"
            "        assert time.monotonic() < until, 'the other suite never ran beside this one'\n"
            "        time.sleep(0.05)\n").format(str(tmp_path))
    (repo / 'zelda-asm' / 'tools' / 'test_slow.py').write_text(
        meet + "\ndef test_slow():\n    meet('asm-runs', 'check-runs')\n")
    (repo / 'zelda-asm' / 'tools' / 'asm.py').write_text(
        meet + "\nmeet('check-runs', 'asm-runs')\nprint('check: ok')\n")
    process = queue.start('test', 'check', 'asm', '--agent', 'tester', '--task', 'suites', cwd=repo)
    assert process.wait(timeout=120) == 0
    row = queue.row('asm+check')                    # a list of suites, shown in the queue's order
    assert [step['name'] for step in row['steps']] == ['test asm', 'asm check']
    refused = queue.start('test', 'asm', 'check', '--agent', 'tester', '--task', 'suites', '--', '-k', 'x', cwd=repo)
    assert refused.wait(timeout=60) == 2            # options after -- go to one suite


def test_a_suite_that_ends_is_shown_done_while_the_others_still_run(queue, tmp_path):
    """Each of a test job's suites is marked as it ends, not all of them when the last one does (the owner, Nov 23:
    "test python: running" under a bar at 995 of 995)."""
    repo = tmp_path / 'repo'
    (repo / 'zelda-asm' / 'tools').mkdir(parents=True)
    (repo / '.git').mkdir()
    (repo / 'zelda-asm' / 'tools' / 'test_quick.py').write_text("def test_quick():\n    pass\n")
    (repo / 'zelda-asm' / 'tools' / 'asm.py').write_text("import time\ntime.sleep(6)\nprint('check: ok')\n")
    process = queue.start('test', 'asm', 'check', '--agent', 'tester', '--task', 'suites', cwd=repo)
    seen = None
    until = time.monotonic() + 60
    while time.monotonic() < until and process.poll() is None:
        row = queue.row('asm+check')
        states = {step['name']: step['status'] for step in (row or {}).get('steps') or []}
        if states.get('test asm') == 'completed':
            seen = states
            break
        time.sleep(0.1)
    assert seen == {'test asm': 'completed', 'asm check': 'running'}, seen
    assert process.wait(timeout=120) == 0
    assert [step['status'] for step in queue.row('asm+check')['steps']] == ['completed', 'completed']


SKIPPED_CODE = 3        # ``job.SKIPPED_CODE``


def test_after_waits_for_its_job_then_runs_and_after_ok_skips_it_when_its_job_did_not_complete(queue):
    """``run --after`` (Dec 18: a pipeline queued up front, no watcher script): the job joins at once, takes no
    place while its job runs and says why (its wrapper, ``job list``), and runs once that job ended, however it
    ended; with ``--after-ok`` a job that did not complete ends it ``skipped`` (exit 3), its closing line naming
    why."""
    first = queue.run('first', *sleeper())
    wait_until(lambda: queue.status('first') == 'running', 60, "first running")
    first_id = queue.row('first')['id']
    later = queue.run('later', *sleeper(0), timeout='5m', extra=('--after', str(first_id)))
    strict = queue.run('strict', *sleeper(0), timeout='5m', extra=('--after', f'#{first_id}', '--after-ok'))
    wait_until(lambda: f'waits for #{first_id} (running) to end (--after)' in later.out.read_text()
               and f'waits for #{first_id} (running) to end (--after-ok)' in strict.out.read_text(), 60, "both wait")
    assert queue.status('later') == queue.status('strict') == 'queued'
    listing = subprocess.run([PYTHON, '-c', WRAPPER, 'list'], capture_output=True, text=True,
                             env=environment(queue.folder), cwd=ROOT, check=True).stdout
    assert listing.count(f'waits: after #{first_id}') == 2
    first.send_signal(signal.SIGTERM)
    assert first.wait(timeout=60) == 128 + signal.SIGTERM
    assert later.wait(timeout=60) == 0 and queue.status('later') == 'completed'
    assert strict.wait(timeout=60) == SKIPPED_CODE
    row = queue.row('strict')
    why = f'not run: #{first_id} interrupted (exit {128 + signal.SIGTERM}), and --after-ok asks each to complete'
    assert (row['status'], row['admitted_ts'], row['result']) == ('skipped', None, why)
    assert f'skipped ({why}) (exit {SKIPPED_CODE})' in strict.out.read_text()


def test_trainings_go_first_two_at_most_and_never_in_the_last_regular_place(queue):
    """Dec 18, under the owner's file (spare too): trainings (``--training``) take spare, then a regular place; a
    third waits for a training slot and says so; a read freed of its place hands it to the read behind it (the
    training may not have a third slot), and a place a training ends goes to the training waiting before the read
    waiting with it, while the other regular place keeps running reads."""
    q.config_path(queue.folder).write_text(q.DEFAULT_TEXT, encoding='utf-8')

    def training(name: str):
        return queue.run(name, *sleeper(), timeout='4h', extra=('--training',))
    first, second = training('t1'), training('t2')
    wait_until(lambda: queue.status('t1') == queue.status('t2') == 'running', 60, "two trainings")
    assert {queue.row('t1')['place'], queue.row('t2')['place']} == {'spare-1', 'regular-1'}
    assert queue.row('t1')['kind'] == 'train'
    read = queue.run('r1', *sleeper(), timeout='30m')
    wait_until(lambda: queue.status('r1') == 'running', 60, "a read in the last regular place")
    assert queue.row('r1')['place'] == 'regular-2'
    third = training('t3')
    behind = queue.run('r2', *sleeper(), timeout='30m')
    wait_until(lambda: 'waits for a training slot (2 of 2 trainings running' in third.out.read_text()
               and queue.status('r2') == 'queued', 60, "t3 and r2 wait")
    read.send_signal(signal.SIGTERM)
    wait_until(lambda: queue.status('r2') == 'running', 60, "r2 in the freed place")
    assert queue.row('r2')['place'] == 'regular-2' and queue.status('t3') == 'queued'
    queue.run('r3', *sleeper(), timeout='30m')
    wait_until(lambda: queue.status('r3') == 'queued', 60, "r3 waits")
    (second if queue.row('t2')['place'] == 'regular-1' else first).send_signal(signal.SIGTERM)
    wait_until(lambda: queue.status('t3') == 'running', 60, "t3 in the place a training freed")
    assert queue.row('t3')['place'] == 'regular-1' and queue.status('r3') == 'queued'


# Job lengths of seconds for the express stop's test (the file's own rule is 1 minute at least).
SHORT_LENGTHS = "from triforce import jobqueue\njobqueue.JOB_LENGTHS = (1.0, 86400.0)\n"


def test_a_job_that_takes_express_by_the_flag_is_stopped_at_its_length(queue):
    """Dec 18 (a 40-minute ``--express`` job held the only express place): a job estimated over express's length
    takes it by ``--express`` and is stopped there at the length, ``timeout`` with the reason; it is told so when
    it joins and when it starts."""
    q.config_path(queue.folder).write_text(NO_SPARE.replace('max-job-length: 10m', 'max-job-length: 3s'),
                                           encoding='utf-8')
    flagged = queue.run('flagged', *sleeper(), timeout='1h', extra=('--express',), prelude=SHORT_LENGTHS)
    assert flagged.wait(timeout=60) == 124
    row = queue.row('flagged')
    assert (row['place'], row['status'], row['result']) == ('express-1', 'timeout',
                                                           "stopped at express's 3 seconds (--express)")
    out = flagged.out.read_text()
    assert 'note: --express with an estimate over 3 seconds: stopped at 3 seconds' in out
    assert '--express: stopped at 3 seconds' in out


# ------------------------------------------------------------------------------------------- time left, begin
# (the run plan's needs, docs/run-plan.md §3: one rule for the queue's card and the plan's ETAs)

def test_time_left_running_takes_the_largest_counter_left_else_the_estimate_less_the_time_run():
    now = 10_000.0
    job = {'status': 'running', 'admitted_ts': now - 600, 'estimate': 3600.0,
           'progress': {'runs': {'done': 50, 'total': 250, 'rate': 2.0},          # 100 s left
                        'train': {'done': 100, 'total': 400, 'rate': 0.5},        # 600 s left
                        'stalled': {'done': 1, 'total': 9, 'rate': 0},            # no rate: not counted
                        'open': {'done': 7, 'total': None, 'rate': 3.0}}}         # no total: not counted
    assert q.time_left(job, now) == 600.0
    assert q.counter_left({'done': 9, 'total': 9, 'rate': 1.0}) is None             # complete
    assert q.counter_left({'done': 1, 'total': 9, 'rate': -1.0}) is None            # a rate under zero
    no_counter = {'status': 'running', 'admitted_ts': now - 600, 'estimate': 3600.0, 'progress': {}}
    assert q.time_left(no_counter, now) == 3000.0
    assert q.time_left({**no_counter, 'admitted_ts': now - 9000}, now) == 0.0       # past its estimate: OVERRUN's
    assert q.time_left({**no_counter, 'estimate': None}, now) is None
    assert q.time_left({'status': 'queued', 'estimate': 120.0}, now) == 120.0       # once it starts
    assert q.time_left({'status': 'queued', 'estimate': None}, now) is None
    for status in q.ENDED:
        assert q.time_left({'status': status, 'estimate': 99.0}, now) == 0.0


def test_begin_names_its_file_in_the_locked_notice(tmp_path):
    import sqlite3
    path = tmp_path / 'plan.db'
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute('PRAGMA journal_mode=WAL')
    holder.execute('BEGIN IMMEDIATE')
    con = sqlite3.connect(path, timeout=0.01, isolation_level=None)
    heard = []
    try:
        with pytest.raises(sqlite3.OperationalError):
            q.begin(con, 0.3, heard.append, what='plan.db')
    finally:
        holder.execute('ROLLBACK')
        holder.close()
        con.close()
    assert heard and heard[0].startswith('plan.db is locked')


def test_a_detached_units_job_is_read_from_its_log(tmp_path, monkeypatch):
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(tmp_path))
    assert q.unit_job('tfjob-x') is None
    q.detached_dir().mkdir()
    (q.detached_dir() / 'tfjob-x.log').write_text('starting\ntriforce job: #42 a-b-c queued\n', encoding='utf-8')
    assert q.unit_job('tfjob-x') == 42


# ------------------------------------------------------------------------------------------------ --item
# (docs/run-plan.md §3 "Linking at the source": main's CLI checks before the job queues, links once it joined, and
# settles before the wrapper exits; the test's "main" is this checkout's own console script, the writer of the
# test's plan.db)

THIS_CLI = Path(sys.executable).parent / 'triforce'


def plan_prelude(cli) -> str:
    return f"from pathlib import Path\nfrom triforce import job as _job\n_job.main_cli = lambda: Path({str(cli)!r})\n"


def item_in_progress(queue, title='tracks'):
    from triforce import runplan as rp
    con = rp.connect(queue.folder)
    try:
        if not con.execute('SELECT 1 FROM plans').fetchone():
            rp.new_plan(con, '2.0.4.0', 'Lead', template='none', writer_root=rp.code_root())
            rp.add_phase(con, None, 'data', 'Lead', 'Data', no_gate=True)
        item = rp.add_item(con, None, 'data', title, 'Lead', key=title)['item']
        rp.start(con, item, 'tester')
        return item
    finally:
        con.close()


def plan_item(queue, item) -> tuple:
    from triforce import runplan as rp
    con = rp.connect(queue.folder)
    try:
        state = con.execute('SELECT state FROM items WHERE id = ?', (item,)).fetchone()[0]
        links = [int(row[0]) for row in con.execute("SELECT value FROM links WHERE item = ? AND kind = 'job'", (item,))]
        return state, links
    finally:
        con.close()


def item_run(queue, name, *command, item, cwd=ROOT, cli=THIS_CLI):
    return queue.start('run', '--agent', 'tester', '--task', 'queue', '--subtask', name, '--desc', f'The {name} job.',
                       '--timeout', '1h', '--item', str(item), '--', *command, cwd=cwd, prelude=plan_prelude(cli))


def test_main_cli_is_found_from_the_codes_own_checkout_whatever_the_folder(tmp_path, monkeypatch):
    from triforce import job
    monkeypatch.chdir(tmp_path)
    assert job.main_checkout(Path(job.__file__).resolve().parent) == Path(
        subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--path-format=absolute', '--git-common-dir'],
                       capture_output=True, text=True, check=True).stdout.strip()).parent
    found = job.main_cli()
    assert found is None or found == job.main_checkout(Path(job.__file__).resolve().parent) / '.venv/bin/triforce'


def test_a_wrong_item_refuses_the_job_before_it_queues(queue):
    item_in_progress(queue)
    process = item_run(queue, 'wrong', 'true', item=99)
    assert process.wait(timeout=60) == 2
    assert 'triforce job: error: --item 99: no item #99' in process.out.read_text()
    assert not queue.rows()


def test_a_job_with_item_is_linked_at_join_and_checks_its_item_off_from_outside_any_repository(queue, tmp_path):
    item = item_in_progress(queue)
    outside = tmp_path / 'outside'
    outside.mkdir()
    process = item_run(queue, 'linked', PYTHON, '-c', 'pass', item=item, cwd=outside)
    assert process.wait(timeout=90) == 0, process.out.read_text()
    out = process.out.read_text()
    assert f'run plan: #{item} linked by tester:' in out
    job_id = queue.row('linked')['id']
    assert plan_item(queue, item) == ('done', [job_id])


def test_a_failing_command_is_still_linked_and_its_item_blocked(queue):
    from triforce import runplan as rp
    item = item_in_progress(queue)
    process = item_run(queue, 'fails', 'false', item=item)
    assert process.wait(timeout=90) == 1
    job_id = queue.row('fails')['id']
    assert plan_item(queue, item) == ('doing', [job_id])
    con = rp.connect(queue.folder)
    try:
        state = rp.load(con, 1)
        rows = rp.read_linked_jobs(state, 5.0)
        assert rp.derive(state, rows, time.time()).item_state[item] == 'blocked'
    finally:
        con.close()


def test_an_unreachable_plan_warns_and_the_job_queues_anyway(queue):
    from triforce import runplan as rp
    item = item_in_progress(queue)
    con = rp.connect(queue.folder)
    con.execute("UPDATE meta SET value = '2' WHERE key = 'schema'")     # a schema waiting for migrate
    con.close()
    process = item_run(queue, 'unreachable', 'true', item=item)
    assert process.wait(timeout=90) == 0
    out = process.out.read_text()
    assert 'the run plan can\'t be reached' in out and f'plan link {item} --job ID' in out
    assert queue.status('unreachable') == 'completed'


def test_a_failing_link_leaves_the_job_running_to_its_end(queue, tmp_path):
    item = item_in_progress(queue)
    fake = tmp_path / 'triforce'
    fake.write_text('#!/bin/sh\n[ "$2" = check-link ] && exit 0\necho "triforce plan: error: boom" >&2\nexit 2\n',
                    encoding='utf-8')
    fake.chmod(0o755)
    process = item_run(queue, 'linkfails', PYTHON, '-c', 'import time; time.sleep(1)', item=item, cli=fake)
    assert process.wait(timeout=90) == 0
    out = process.out.read_text()
    assert 'the run plan link failed (exit 2: triforce plan: error: boom); link it by hand' in out
    row = queue.row('linkfails')
    assert row['status'] == 'completed' and row['exit_code'] == 0
    assert plan_item(queue, item) == ('doing', [])

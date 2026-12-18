"""The cutover to queue v2 with real wrappers of the code before it (temporary: deleted with the cutover's bullet in
docs/architecture.md, once no wrapper of that code runs).  The owner's one hard rule for it (Dec 18): "Any cutover
weirdness is fine...as long as we don't lose and have to restart work": a job that runs under a wrapper of the old
code when this code arrives must run to its end, report its progress and speed on the way and finish as its child
did; and a wrapper of the old code that slips in after the cutover must disturb no job of this code.

The old code is ``OLD_COMMIT``'s ``triforce`` package (r45-int before queue v2; main's ``51accda5`` has the same
queue code), taken from git into a folder of the test's (``git archive``) and run from there: its wrappers and its
child import it, never this checkout's.  The database is the test's own, made by the old code first."""

import os
import sqlite3
import subprocess
import time
from pathlib import Path

import pytest

from triforce import jobqueue as q

from .conftest import ROOT
from .test_job_queue import PYTHON, WRAPPER, environment, wait_until

OLD_COMMIT = '0032dff1'
# The old wrapper, its poll, grace and speed samples short (the same settings as ``WRAPPER``'s, in the old code).
OLD_WRAPPER = r'''
import sys
from triforce import jobqueue, jobspeed, job
jobqueue.POLL_SECONDS = 0.1
jobspeed.SAMPLE_SECONDS = 0.2
job.GRACE_SECONDS = 2.0
sys.exit(job.main(sys.argv[1:]))
'''
# A long job as the old code's tools are: it reports its progress and a training's speed into its row (the old
# ``jobs``), until the file ``argv[1]`` is there; then its last report, and exit 0.
CHILD = r'''
import sys, time
from pathlib import Path
from triforce import jobs
jobs.jobspeed.gpu_megabytes = lambda pid=None: None
go, speed, steps = Path(sys.argv[1]), jobs.Speed('hitnet-768 eager', 20, '4:0.25', total=1e9), 0.0
while not go.exists():
    steps += 1000.0
    speed.update(steps)
    jobs.progress(steps, 1e9, 'steps', force=True)
    time.sleep(0.05)
jobs.progress(1e9, 1e9, 'steps', force=True)
print('the old child ends', flush=True)
'''
# The owner's queues' file (Nov 24 to Dec 18): the default without the machine's entry, which the old code refuses.
OWNERS_FILE = q.DEFAULT_TEXT.rsplit('\n\n- max-trainings', 1)[0] + '\n'


@pytest.fixture(scope='module')
def old_code(tmp_path_factory) -> Path:
    """A folder holding the old ``triforce`` package (and its ``VERSION``), as of ``OLD_COMMIT``."""
    folder = tmp_path_factory.mktemp('old-code')
    archive = subprocess.run(['git', '-C', str(ROOT), 'archive', OLD_COMMIT, 'triforce', 'VERSION'],
                             capture_output=True, check=False)
    if archive.returncode != 0:
        pytest.skip(f"no {OLD_COMMIT} in this clone: {archive.stderr.decode(errors='replace').strip()}")
    subprocess.run(['tar', '-x', '-C', str(folder)], input=archive.stdout, check=True)
    return folder


class Line:
    """A queue folder of the test's with old and new wrappers started into it."""

    def __init__(self, folder: Path, old: Path):
        self.folder, self.old, self.started = folder, old, []
        folder.mkdir()
        q.config_path(folder).write_text(OWNERS_FILE, encoding='utf-8')
        (folder / 'loadavg').write_text('3.00 1.00 1.00 2/900 4242\n', encoding='utf-8')

    def _start(self, code: str, cwd: Path, args: list) -> subprocess.Popen:
        out = self.folder / f'out-{len(self.started)}.txt'
        with open(out, 'w', encoding='utf-8') as file:
            process = subprocess.Popen([PYTHON, '-c', code, *args], stdout=file, stderr=subprocess.STDOUT,  # pylint: disable=consider-using-with
                                       cwd=cwd, env=environment(self.folder))
        process.out = out
        self.started.append(process)
        return process

    def run(self, old: bool, name: str, *command: str, extra=()) -> subprocess.Popen:
        """``triforce job run`` of ``command`` by a wrapper of the old code (run from its folder: the wrapper and
        its child import it) or of this code."""
        args = ['run', '--agent', 'old' if old else 'new', '--task', 'cutover', '--subtask', name, '--desc',
                f'The {name} job.', '--timeout', '1h', *extra, '--', *command]
        return self._start(OLD_WRAPPER, self.old, args) if old else self._start(WRAPPER, ROOT, args)

    def _read(self, sql: str, args: tuple = ()) -> list:
        """Rows of ``sql``, read-only (the test never makes the file: a wrapper does); [] before there is one."""
        path = self.folder / q.DB_NAME
        if not path.is_file():
            return []
        con = sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)
        con.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in con.execute(sql, args)]
        except sqlite3.OperationalError as error:
            if 'no such table' in str(error):       # the file is there, its tables not yet
                return []
            raise
        finally:
            con.close()

    def row(self, subtask: str):
        return next(iter(self._read("SELECT * FROM jobs WHERE subtask = ?", (subtask,))), None)

    def columns(self) -> set:
        return {row['name'] for row in self._read('PRAGMA table_info(jobs)')}

    def samples(self, job_id: int) -> list:
        return [row['ts'] for row in self._read("SELECT ts FROM speed_samples WHERE job = ?", (job_id,))]

    def close(self):
        for process in self.started:
            if process.poll() is None:
                process.kill()
            process.wait()


@pytest.fixture
def line(tmp_path, old_code):
    queue = Line(tmp_path / 'queue', old_code)
    yield queue
    queue.close()


def progress(row: dict) -> dict:
    import json
    return json.loads(row['progress'] or '{}').get('steps') or {}


def test_a_job_under_an_old_wrapper_runs_to_its_end_through_the_cutover(line, tmp_path, monkeypatch):
    """An old wrapper's long job (its progress and speed reported the old way) runs while this code's wrappers join
    the same database (the join adds this code's columns), run jobs of every new kind (a training, an ``--after``
    job, an ``--after-ok`` job skipped), and ``job list`` and the GUI read it: the old wrapper reports on, its
    child ends, it finishes ``completed`` with the child's exit 0 and frees its place, and says no error."""
    go = tmp_path / 'go'
    old = line.run(True, 'old-index', PYTHON, '-c', CHILD, str(go))
    wait_until(lambda: (line.row('old-index') or {}).get('status') == 'running', 60, "the old job runs")
    old_id, place = line.row('old-index')['id'], line.row('old-index')['place']
    assert line.row('old-index')['queues_aware'] == 1               # the old code's own mark: its wrapper ran
    wait_until(lambda: len(line.samples(old_id)) >= 2, 60, "the old wrapper's speed samples")
    assert 'after' not in line.columns()                            # the old code's schema

    began = time.time()
    training = line.run(False, 'new-training', PYTHON, '-c', 'import time; time.sleep(1)', extra=('--training',))
    wait_until(lambda: line.row('new-training') is not None, 60, "the new training joins")
    assert {'after', 'after_ok', 'ready_ts'} <= line.columns()      # its join's setup, the old job running
    after = line.run(False, 'new-after', 'true', extra=('--after', str(line.row('new-training')['id'])))
    failing = line.run(False, 'new-fails', 'false')
    assert failing.wait(timeout=60) == 1
    skipped = line.run(False, 'new-skipped', 'true',
                       extra=('--after', str(line.row('new-fails')['id']), '--after-ok'))
    assert training.wait(timeout=60) == 0 and after.wait(timeout=60) == 0 and skipped.wait(timeout=60) == 3
    listing = subprocess.run([PYTHON, '-m', 'triforce.cli', 'job', 'list'], capture_output=True, text=True,
                             env=environment(line.folder), cwd=ROOT, check=False, timeout=60)
    assert listing.returncode == 0 and f'#{old_id}' in listing.stdout, listing.stdout + listing.stderr
    from .test_training_gui import gui     # pylint: disable=import-outside-toplevel
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(line.folder))
    jobs, _, _ = gui.read_queue(time.time())
    assert old_id in {job['id'] for job in jobs}

    reported = progress(line.row('old-index'))['done']
    wait_until(lambda: progress(line.row('old-index'))['done'] > reported, 60, "the old job reports on")
    wait_until(lambda: max(line.samples(old_id)) > time.time() - 1 and max(line.samples(old_id)) > began, 60,
               "the old wrapper samples on")
    go.write_text('')
    assert old.wait(timeout=60) == 0, old.out.read_text()
    row = line.row('old-index')
    assert (row['status'], row['exit_code']) == ('completed', 0) and progress(row)['done'] == 1e9
    held = q.take_lock(q.lock_path(line.folder, place))
    assert held is not None                                         # its place is free
    os.close(held)
    said = old.out.read_text()
    assert 'the old child ends' in said and 'Traceback' not in said and 'Error' not in said, said


def test_an_old_wrapper_that_slips_in_after_the_cutover_disturbs_no_job_of_this_code(line, tmp_path):
    """The recipe forbids it, but a wrapper of the old code that joins a line of this code (a frozen worktree's own
    ``triforce job``) kills nothing: this code's running job runs on to its end, and the old wrapper's own job runs
    too (by its old rules)."""
    go = tmp_path / 'go'
    script = f"import time; from pathlib import Path\nwhile not Path({str(go)!r}).exists(): time.sleep(0.05)"
    new = line.run(False, 'new-long', PYTHON, '-c', script, extra=('--training',))
    wait_until(lambda: (line.row('new-long') or {}).get('status') == 'running', 60, "the new job runs")
    old = line.run(True, 'old-late', PYTHON, '-c', 'print("the late old job ran")')
    assert old.wait(timeout=60) == 0, old.out.read_text()
    said = old.out.read_text()
    assert 'the late old job ran' in said and 'Traceback' not in said, said
    assert (line.row('old-late')['status'], line.row('old-late')['queues_aware']) == ('completed', 1)   # the old code
    assert new.poll() is None and line.row('new-long')['status'] == 'running'
    go.write_text('')
    assert new.wait(timeout=60) == 0, new.out.read_text()
    assert line.row('new-long')['status'] == 'completed'

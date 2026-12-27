"""The change from the lanes to the one line (``scripts/queue_cutover.py``) with real wrappers of the code before it: a
job that runs goes on to its end and is recorded there, a job that waits is stopped without starting and listed to be
queued anew, and no wrapper of that code joins or starts a job afterwards.  Temporary: deleted with the script, once
the old queue's last job has ended (docs/job-queue.md "The cutover").

The old code is ``OLD_COMMIT``'s ``triforce`` package, taken from git into a folder of the test's (``git archive``) and
run from there.  The queue is the test's own, made by the old code first."""

import json
import shlex
import signal
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from triforce import job, jobline
from triforce import jobqueue as q

from .conftest import ROOT
from .test_job_queue import PYTHON, SETTINGS, WRAPPER, Queue, environment, sleeper, wait_until

sys.path.insert(0, str(ROOT / 'scripts'))
import queue_cutover  # noqa: E402  pylint: disable=wrong-import-position

OLD_COMMIT = '598558ca'
OLD_WRAPPER = r'''
import sys
from triforce import jobqueue, jobspeed, job
jobqueue.POLL_SECONDS = 0.1
jobspeed.SAMPLE_SECONDS = 0.2
job.GRACE_SECONDS = 2.0
sys.exit(job.main(sys.argv[2:]))       # ``triforce job ...``
'''
CUTOVER = r'''
import sys
sys.path.insert(0, 'scripts')
import queue_cutover
queue_cutover.WAIT_SECONDS = 5.0
sys.exit(queue_cutover.main())
'''
# A long job as the old code's tools are: it reports its progress and a training's speed into its row, until the file
# ``argv[1]`` is there.
CHILD = r'''
import sys, time
from pathlib import Path
from triforce import jobs
go, speed, steps = Path(sys.argv[1]), jobs.Speed('hitnet-768 graphs', 20, '4:0.25', total=1e9), 0.0
while not go.exists():
    steps += 1000.0
    speed.update(steps)
    jobs.progress(steps, 1e9, 'steps', force=True)
    time.sleep(0.05)
print('the old child ends', flush=True)
'''


@pytest.fixture(scope='module')
def old_code(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp('old-code')
    archive = subprocess.run(['git', '-C', str(ROOT), 'archive', OLD_COMMIT, 'triforce', 'VERSION'],
                             capture_output=True, check=False)
    if archive.returncode != 0:
        pytest.skip(f"no {OLD_COMMIT} in this clone: {archive.stderr.decode(errors='replace').strip()}")
    subprocess.run(['tar', '-x', '-C', str(folder)], input=archive.stdout, check=True)
    (folder / 'bin').mkdir()
    (folder / 'bin' / 'triforce').write_text(f'import sys; sys.path.insert(0, {str(folder)!r})\n{OLD_WRAPPER}')
    return folder


class Old(Queue):
    """A queue folder with wrappers of the old code started into it, and this code's (``run``)."""

    def __init__(self, folder: Path, old: Path):
        super().__init__(folder)
        self.old = old
        (folder / 'bin').mkdir(parents=True)
        self.set_load(3.0)

    def old_run(self, name: str, *command: str, extra=()) -> subprocess.Popen:
        out = self.folder / f'old-{name}.txt'
        with open(out, 'w', encoding='utf-8') as file:
            process = subprocess.Popen(  # pylint: disable=consider-using-with
                [PYTHON, str(self.old / 'bin' / 'triforce'), 'job', 'run', '--agent', 'Old', '--task', 'cutover',
                 '--subtask', name, '--desc', f"The {name} job, 'quoted'.", '--timeout', '1h', *extra, '--', *command],
                stdout=file, stderr=subprocess.STDOUT, cwd=self.old, env=environment(self.folder))
        process.out = out
        self.started.append(process)
        return process

    def rows(self) -> list[dict]:
        con = q.reporter(self.folder)
        if con is None:
            return []
        try:
            return q.read_jobs(con)
        except sqlite3.OperationalError:        # its tables are not there yet
            return []
        finally:
            con.close()

    def cutover(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([PYTHON, '-c', CUTOVER, *args], capture_output=True, text=True, cwd=ROOT, check=False,
                              env=environment(self.folder), timeout=120)

    def ask(self, *args: str) -> subprocess.CompletedProcess:
        """This code's ``triforce job ARGS``."""
        return subprocess.run([PYTHON, '-c', WRAPPER, *args], capture_output=True, text=True, cwd=ROOT, check=False,
                              env=environment(self.folder), timeout=60)


@pytest.fixture
def queue(tmp_path, old_code):
    line = Old(tmp_path / 'queue', old_code)
    yield line
    line.close()


def test_what_runs_drains_what_waits_is_stopped_and_listed_and_old_code_is_out(queue, tmp_path):
    go = tmp_path / 'go'
    runs = queue.old_run('runs', PYTHON, '-c', CHILD, str(go))
    wait_until(lambda: queue.status('runs') == 'running', 60, "the old job runs")
    running = queue.row('runs')['id']
    behind = queue.old_run('behind', 'touch', str(tmp_path / 'started'), extra=('--after', str(running), '--after-ok'))
    wait_until(lambda: queue.status('behind') == 'queued', 60, "an old job waits")
    last = queue.old_run('last', 'echo', 'a b', extra=('--after', str(queue.row('behind')['id'])))
    wait_until(lambda: queue.status('last') == 'queued', 60, "another behind it")

    refused = queue.ask('list')
    assert refused.returncode == 2 and 'scripts/queue_cutover.py' in refused.stderr
    said = queue.cutover()
    assert said.returncode == 0 and '2 jobs of the old queue wait' in said.stdout, said.stderr
    assert queue.status('behind') == 'queued' and not (queue.folder / 'queue-lanes.db').exists()    # only said

    done = queue.cutover('--apply')
    assert done.returncode == 0, done.stdout + done.stderr
    assert behind.wait(timeout=30) == last.wait(timeout=30) == 128 + signal.SIGTERM
    assert queue.status('behind') == queue.status('last') == 'interrupted'
    assert jobline.config_path(queue.folder).read_text() == jobline.DEFAULT_TEXT
    assert (queue.folder / 'queue-lanes.db').is_file()
    script = (queue.folder / 'requeue-Old.sh').read_text()
    assert '--after 1 --after-ok -- touch' in script and '--after $(new 2) -- echo' in script

    # The listed script queues them anew, the ids going on, behind the old job that still runs.
    jobline.config_path(queue.folder).write_text(SETTINGS)
    fake = tmp_path / 'triforce'
    calls = tmp_path / 'calls'
    fake.write_text(f'#!/bin/sh\necho "$@" >> {calls}\necho $(( $(wc -l < {calls}) + 3 ))\n')
    fake.chmod(0o755)
    listed = script.replace(next(line for line in script.splitlines() if line.startswith('T=')), f'T={fake}')
    again = tmp_path / 'requeue-Old.sh'
    again.write_text(listed)
    for _ in range(2):                  # what is queued already is left alone
        subprocess.run(['bash', str(again)], check=True, capture_output=True)
    first, second = calls.read_text().splitlines()
    assert "--desc The behind job, 'quoted'. --priority 2 --timeout 3600s --after 1 --after-ok -- touch" in first
    assert '--after 4 -- echo a b' in second
    new = queue.run('new', *sleeper(0), extra=('--after', str(running), '--after-ok'))
    wait_until(lambda: queue.status('new') == 'queued', 60, "a new job waits for the old one")
    assert queue.row('new')['id'] == 4
    beside = queue.run('beside', *sleeper(0))
    assert beside.wait(timeout=60) == 0 and queue.row('beside')['place'] == 'regular-2'     # the old job has slot 1

    # The old wrapper goes on reporting and records the end; its place and the job behind it follow.
    before = queue.row('runs')['progress']['steps']['done']
    wait_until(lambda: queue.row('runs')['progress']['steps']['done'] > before, 60, "the old job reports on")
    assert queue.cutover('--finish').returncode != 0
    go.write_text('')
    assert runs.wait(timeout=60) == 0, runs.out.read_text()
    assert (queue.status('runs'), queue.row('runs')['exit_code']) == ('completed', 0)
    assert 'the old child ends' in runs.out.read_text() and 'Traceback' not in runs.out.read_text()
    assert new.wait(timeout=60) == 0

    # Old code is out, before and after the lanes' columns are dropped.
    for _ in range(2):
        late = queue.old_run('late', 'touch', str(tmp_path / 'started'))
        assert late.wait(timeout=60) != 0
        assert 'this triforce job is from before the one line' in late.out.read_text()
        done = queue.cutover('--finish')
        assert done.returncode == 0, done.stderr
    con = q.connect(queue.folder)
    names = {row['name'] for row in con.execute('PRAGMA table_info(jobs)')}
    con.close()
    assert names == {'id', *q._COLUMNS}         # pylint: disable=protected-access
    assert len(queue.rows()) == 5 and not (tmp_path / 'started').exists()


def test_nothing_changes_while_a_waiting_wrapper_wont_stop_and_a_second_try_lists_every_job(queue, tmp_path):
    runs = queue.old_run('runs', PYTHON, '-c', CHILD, str(tmp_path / 'go'))
    wait_until(lambda: queue.status('runs') == 'running', 60, "the old job runs")
    after = ('--after', str(queue.row('runs')['id']))
    names = ('first', 'second')
    waiting = [queue.old_run(name, 'touch', str(tmp_path / 'started'), extra=after) for name in names]
    wait_until(lambda: all(queue.status(name) == 'queued' for name in names), 60, "two old jobs wait")
    waiting[1].send_signal(signal.SIGSTOP)
    said = queue.cutover('--apply')
    assert said.returncode == 1 and 'nothing is changed yet' in said.stdout
    assert f"pid {waiting[1].pid}" in said.stdout and f"pid {waiting[0].pid}" not in said.stdout
    assert not (queue.folder / 'queue-lanes.db').exists() and queue.ask('list').returncode == 2
    waiting[1].send_signal(signal.SIGCONT)
    assert queue.cutover('--apply').returncode == 0
    script = (queue.folder / 'requeue-Old.sh').read_text()
    assert '--subtask first' in script and '--subtask second' in script     # the first try's too
    assert waiting[1].wait(timeout=30) == 128 + signal.SIGTERM and not (tmp_path / 'started').exists()

    # And back: refused while a job of the new line is there, then the old code works on its file again.
    jobline.config_path(queue.folder).write_text(SETTINGS)
    new = queue.run('new', *sleeper(0), extra=after)
    wait_until(lambda: queue.status('new') == 'queued', 60, "a new job waits")
    assert 'new' in queue.cutover('--undo').stderr
    new.send_signal(signal.SIGTERM)
    new.wait(timeout=30)
    done = queue.cutover('--undo')
    assert done.returncode == 0, done.stderr
    assert queue.ask('list').returncode == 2
    (tmp_path / 'go').write_text('')
    assert runs.wait(timeout=60) == 0
    assert queue.old_run('back', 'true').wait(timeout=90) == 0


def test_every_line_of_the_list_is_a_command_the_queue_takes(tmp_path):
    """A run queues anew as it was, a training with ``--vram``; a build, a suite, a setup or a race is a comment, and a
    job behind another agent's job says so and is refused until its new id is written in."""
    con = q.connect(tmp_path)
    with q.transaction(con):
        q.setup(con)
        for name in ('jobs_join', 'jobs_start'):
            con.execute(f'DROP TRIGGER {name}')

    def add(agent, verb, subtask, command, after=None, **fields):
        fields = {'agent': agent, 'task': 't', 'verb': verb, 'kind': verb, 'subtask': subtask, 'description': 'It is.',
                  'cwd': str(tmp_path), 'estimate': 60.0, 'status': 'queued', 'command': json.dumps(command),
                  'after': after and json.dumps(after), **fields}
        return con.execute(f"INSERT INTO jobs ({', '.join(fields)}) VALUES ({', '.join('?' * len(fields))})",
                           tuple(fields.values())).lastrowid
    add('A', 'run', 'done', ['x'], kind='train', status='completed', speed=json.dumps({'gpu_peak_mb': 5400}))
    train = add('A', 'run', 'tr', ['python', '-m', 'triforce.lab.train'], kind='train')
    suite = add('A', 'test', 'python+asm+build', ['pytest'])
    ids = [train, suite, add('A', 'setup', 'b', ['triforce', 'job', 'setup', 'b', '--from', 'main']),
           add('A', 'golden', 'g', ['zelda-headless.py']), add('A', 'run', 'own', ['a'], [train, suite]),
           add('B', 'run', 'theirs', ['b'], [train], after_ok=1)]
    texts = {agent: text for agent, (_, text) in queue_cutover.requeue_files(con, ids, {}).items()}
    con.close()
    commands = [shlex.split(line) for text in texts.values() for line in text.splitlines() if line.startswith('queue ')]
    assert len(commands) == 3
    for words in commands:
        dash = words.index('--')
        parsed = [word.replace(f'NEW-ID-OF-{suite}', '9').replace(f'NEW-ID-OF-{train}', '9') for word in words[3:dash]]
        parsed = ' '.join(parsed).replace(f'$(new {train})', '8')
        job.build_parser().parse_args(['run', *shlex.split(parsed.replace('It is.', "'It is.'"))])
    assert '--vram 6G' in texts['A'] and 'triforce job test python asm --build --agent A' in texts['A']
    assert f"it waited for #{train} (A's, who queues it anew)" in texts['B']
    with pytest.raises(SystemExit):
        job.build_parser().parse_args(['run', *commands[-1][3:commands[-1].index('--')]])


def test_an_old_wrapper_nobody_stopped_never_starts_its_job(queue, tmp_path):
    """One the cutover could not reach: the new line goes on beside it, shows it and gives it no turn; when its turn
    comes by its own rules the database refuses the start, and it ends."""
    go = tmp_path / 'go'
    runs = queue.old_run('runs', PYTHON, '-c', CHILD, str(go))
    wait_until(lambda: queue.status('runs') == 'running', 60, "the old job runs")
    waits = queue.old_run('waits', 'touch', str(tmp_path / 'started'), extra=('--after', str(queue.row('runs')['id'])))
    wait_until(lambda: queue.status('waits') == 'queued', 60, "an old job waits")
    con = q.reporter(queue.folder)
    with q.transaction(con):
        q.setup(con)
    con.close()
    jobline.config_path(queue.folder).write_text(SETTINGS)
    assert queue.run('beside', *sleeper(0)).wait(timeout=60) == 0
    listed = queue.ask('list')
    assert listed.returncode == 0 and 'is of the old queue and never starts' in listed.stdout, listed.stderr
    given = queue.ask('priority', str(queue.row('waits')['id']), '1', '--agent', 'Old')
    assert given.returncode == 2 and 'is of the old queue and never starts' in given.stderr
    assert queue.status('waits') == 'queued'
    go.write_text('')
    assert runs.wait(timeout=60) == 0
    assert waits.wait(timeout=60) != 0 and 'queue it with --priority' in waits.out.read_text()
    assert not (tmp_path / 'started').exists()
    assert queue.run('new', *sleeper(0)).wait(timeout=60) == 0 and queue.status('waits') == 'dead'

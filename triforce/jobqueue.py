"""The machine's job queue: one scheduler, run by ``triforce job`` (``triforce.job``), no server process.

Every heavy job on the machine (a training, an evaluation, a chain, a batch, a round, a 250 test, a golden race, a
script) and every build or test suite goes through ``triforce job``: the wrapper takes the job's place in line before
the command starts, waits for a free place, runs the command as its child at the queue's priority, and records how
it ended.  The tools themselves never wait (they only tell the wrapper their work, ``jobs.announce``, and report
progress in their log folders).

State.  One SQLite database, ``queue_dir()/queue.db`` (``$TRIFORCE_QUEUE_DIR``, else ``$XDG_STATE_HOME/triforce``,
else ``$HOME/.local/state/triforce``), in WAL mode; every decision is one ``BEGIN IMMEDIATE`` transaction, so two
wrappers never decide at once, and a wrapper waits out a database another connection keeps locked (``begin``: a
stalled disk ends no wrapper and no job).  ``jobs`` holds one row per job (who: ``agent``, ``task``, ``subtask``,
``description``; what: ``verb``, ``kind``, ``command``, ``work``, ``estimate``; where it stands: ``status``,
``place``, the times, ``exit_code``, ``result``; its progress: ``log_dir``, ``plan``, ``steps``); ``history`` one
row per finished job (its kind, work, estimate and the seconds it actually ran), which the rates are refitted from.
The schema changes at a wrapper's join alone (``setup``); a job's command reports into its row through
``reporter``, which never changes it.

Mutexes are kernel file locks in ``queue_dir()/locks``: each place is a lock file named for its queue and its number
(``regular-1``, ``regular-2``, ``express-1``, ``spare-1`` in the jobs lane, ``tools-1``, ``tools-2`` in the tools
lane), and a job runs only while its wrapper holds that place's ``flock`` (handed to the command too, so a place stays
taken while anything that inherited it still runs).  Each wrapper also holds the lock of its own job file
(``job-<id>``) for its lifetime: a job whose file lock can be taken is dead (its wrapper is gone), and the kernel
frees its place by itself.  No /proc heuristics, no stale entries: ``sweep`` marks the dead ones at every decision.

Why no daemon: a server is one more thing that can be down while the owner is away; with locks and one database the
queue works as long as the wrappers do, and a wrapper that dies takes only its own job with it.

The queues (the owner, Nov 24: "configurable from a yaml file [...] we just edit/save the file and the queue can
work a bit differently").  One file, ``queue_dir()/queues.yaml`` (``config_path``; the default, ``DEFAULT_TEXT``,
without it; ``triforce job queues --init`` writes it), read by every waiting wrapper at each check of its turn: a
list of queues, each a ``name``, ``max-parallel`` (its places) and optionally ``max-job-length`` (only a job
estimated at or under it, or run with ``--express``, takes it; one that takes it by ``--express`` is stopped at that
length), ``load-average-max`` (a place of it is given to a job other than a training only while the machine's
1-minute load average is at or under the line: ``Gate``, one reading shared by every wrapper through the database,
taken again once it is ``LOAD_SECONDS`` old) and ``start-every`` (at most one job starts in the queue in that time:
``Gate``, from the jobs' ``admitted_ts``); and one entry without a name, the machine's rules (``Rules``, each key
optional): ``max-trainings``, ``busy-load`` and ``max-suites``.  The queue named ``tools`` takes the builds and test
suites and nothing else.  A file that can't be read or breaks a rule (``parse_config``: the limits ``MAX_PARALLEL``,
``MAX_PLACES``, ``JOB_LENGTHS``, ``LOAD_LINES``, ``START_EVERY``, ``RULE_LIMITS``) is ignored, loudly, and the
configuration last in force stays (``load_config``).

Lanes.  The jobs lane: the waiting trainings first (Dec 18: a read took the place a training ended while the next
training waited), then the other jobs; each part ordered by score, ``estimate - AGING x seconds waited`` (lowest
first; ties by join time), so a short job goes before a long one and a long one moves up as it waits; in that order
each takes the first free place of the first queue it may take, the queues tried in the file's order (``options``,
``assign``): with the default a job of 10 minutes or less tries express, then regular, then spare; a longer one
regular, then spare; a training spare, then regular.  A job that gets none waits, and one behind it may still take a
place it can use.  The tools lane (builds and test suites): first come, first served, in the tools queue only, held
by the busy load (below) until it has waited ``TOOLS_PATIENCE``.  A waiting wrapper holds no model and no GPU
memory; it checks its turn every ``POLL_SECONDS``.

The machine's rules (Dec 18, ``Rules``; the entry without a name, each key's default in ``Rules``).  At most
``max-trainings`` trainings (``is_training``: kind ``train``, what ``triforce train`` and ``triforce.lab.train``
announce, ``run --training`` declares, a command naming a training's entry point is) run at once, whatever the
places: a training over it waits for a training slot, the places it would take go to the jobs behind it; no load
line holds a training.  A training takes the queues a load line holds from the other jobs before the open ones
(``Queue.open``: neither ``max-job-length`` nor ``load-average-max``), and never the last place of the open queues
that holds no training (``keeps_open``): under the owner's file two trainings run in spare and one regular place, and
the other regular place always runs the long jobs that are not trainings, at any load.  Above ``busy-load`` no job
but a training starts in tools or in a queue with a ``max-job-length`` or a ``load-average-max``
(``Queue.busy_load``), and under it one a minute (``Gate``); the open queues still start any job.  At most
``max-suites`` full test suites (kind ``suite``: ``test`` of the python or rust suite) run at once in tools; a build
or a light suite still takes the other place.

After (Dec 18, ``run --after JOB[,JOB] [--after-ok]``): a job waits in line, taking no place, until every job it
names has ended (``after_states``); then it is ready (``ready_ts``, from which its wait counts) and takes its turn as
any other.  With ``--after-ok`` one that ended other than ``completed`` ends it ``skipped``, never run.

Moving a job up (the owner, Nov 23; ``move_to_top``, ``triforce job top ID [--undo]``, the training GUI's right
click on a waiting job): a waiting job can be put at the top of its own line, the jobs line or the tools line,
ahead of every job not moved, trainings included (several moved: the one moved last first).  Only the order
changes: nothing running stops, a job that may not take the express place still may not, a training still waits
for a training slot and an ``--after`` job for its jobs.  The mark is ``top_ts`` in its row; the record keeps that
it was moved (``moved_ts``, ``history.moved``).

Estimates.  A tool's work (``UNITS``: training steps, evaluation episodes, chain route steps) comes from its arguments
(``jobs.announce``, asked before anything loads); its estimate is the work at the rates refitted from ``history``
(``rates``: per unit, over the ``RATE_WINDOW`` latest completed jobs that did some of it).  A chain is estimated by
its shape instead (``chain_model``, the owner, Nov 23: "Fix the estimate [...] It would have been fine if not for
estimating 37 hours"): its seconds per run learned from the last chains of that segment; a segment never seen by
the rate per route step it asks for.  A command the queue can't measure (a script, a golden race, an old version's
tool) is estimated by its
``--timeout``.  ``calibration`` compares estimates with what the jobs actually ran, per kind; a running job past
``OVERRUN`` x its estimate is flagged (``overrun``)."""

import ctypes
import fcntl
import json
import math
import os
import re
import sqlite3
import statistics
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

QUEUE_DIR_ENV = 'TRIFORCE_QUEUE_DIR'
DB_NAME = 'queue.db'
LOCKS_DIR = 'locks'
JOBS_LANE, TOOLS_LANE = 'jobs', 'tools'
LIVE = ('queued', 'running')
# ``skipped``: an ``--after-ok`` job whose jobs did not all complete, ended without running (``after_states``).
ENDED = ('completed', 'failed', 'interrupted', 'timeout', 'dead', 'skipped')
TRAINING_KIND = 'train'              # a training (``is_training``): what the training tools announce, run --training
SUITE_KIND = 'suite'                 # a full test suite (``is_suite``): ``test`` of the python or rust suite
POLL_SECONDS = 1.0                   # how often a waiting wrapper checks its turn
UPDATE_SECONDS = 300.0               # how often it says it still waits
RECENT_SECONDS = 3600                # an ended job stays in `job list` and the training GUI's 'finished' this long
AGING = 0.5                          # the line's score: estimate - AGING * seconds waited (lowest starts first)
OVERRUN = 2.0                        # a running job past this many times its estimate is flagged

# A locked database (Nov 30: the weekly fstrim stalled the disk for 2m17s, a commit waiting on it held the write lock
# past the busy timeout, and five waiting wrappers died of "database is locked"): one statement waits ``BUSY_SECONDS``
# for another connection's write lock (SQLite's busy timeout); a wrapper's transaction then tries again (``begin``),
# pausing from the first to the last of ``LOCKED_PAUSES`` (doubling), for up to ``LOCKED_SECONDS`` in all, and says
# so in its log at once, then every ``LOCKED_NOTICE_SECONDS``.
BUSY_SECONDS = 60.0
LOCKED_SECONDS = 3600.0
LOCKED_NOTICE_SECONDS = 60.0
LOCKED_PAUSES = (0.25, 8.0)

# Work and rates.  A job's ``work`` is how much it asked for in a few coarse units; its estimate (seconds) is the sum
# of amount x rate, a rate (seconds per unit) refitted from the history (``rates``), else these defaults, measured on
# the training machine (Nov 15) from 259 round runs (0.00044 s per training step), 801 batch family evaluations
# (0.046 s per episode) and 168 batch chains (0.0026 s per run per route step played).
UNITS = ('train_steps', 'eval_episodes', 'chain_steps')
DEFAULT_RATES = {'train_steps': 0.00044, 'eval_episodes': 0.046, 'chain_steps': 0.0026}
RATE_WINDOW = 20                     # the latest completed jobs a rate (and a kind's calibration) is taken over
# Chains (``chain_model``; measured Nov 23 over the 64 chains and batches of the history): a chain takes
# ``CHAIN_START_SECONDS`` + runs x run-seconds / lanes, its run-seconds the median of the last ``SHAPE_WINDOW`` of
# its shape (a short window follows the machine's load, which moves a segment's time 2-3x within a day); a shape
# never seen takes the rate per route step asked (``rates``), as every chain did before.  ``lanes``: the games that
# really play side by side, min(parallel, runs).  A chain of fewer than ``SHAPE_MIN_RUNS`` runs is a smoke and
# teaches nothing: its time is the team's loading and a few long runs (Nov 24: a 5-run smoke of the 250 test at
# --parallel 10, 233 s, read as 445 s a run, and the next 250 test was estimated at 3 hours for its 10-22 minutes).
CHAIN_START_SECONDS = 10.0
SHAPE_WINDOW = 3
SHAPE_MIN_RUNS = 20


def chain_lanes(chain: dict) -> int:
    """The games of ``chain`` that play side by side: its ``parallel`` envs, no more than its runs."""
    return max(1, min(chain.get('parallel') or 1, chain.get('runs') or 1))

_COLUMNS = {
    'agent': 'TEXT', 'task': 'TEXT', 'subtask': 'TEXT', 'description': 'TEXT', 'name': 'TEXT', 'verb': 'TEXT',
    'lane': 'TEXT', 'kind': 'TEXT', 'command': 'TEXT', 'cwd': 'TEXT', 'checkout': 'TEXT', 'branch': 'TEXT',
    'commit_id': 'TEXT', 'host': 'TEXT', 'pid': 'INTEGER', 'child': 'INTEGER', 'nice': 'INTEGER', 'work': 'TEXT',
    'estimate': 'REAL', 'express': 'INTEGER', 'timeout': 'REAL', 'status': 'TEXT', 'place': 'TEXT',
    'queued_ts': 'REAL', 'admitted_ts': 'REAL', 'finished_ts': 'REAL', 'exit_code': 'INTEGER', 'result': 'TEXT',
    'log_dir': 'TEXT', 'plan': 'TEXT', 'steps': 'TEXT', 'progress': 'TEXT', 'flags': 'TEXT',
    # Moving a waiting job to the top of its line (``move_to_top``): ``top_ts`` when it was moved (None: its own
    # place; cleared by an undo), ``moved_ts`` when it was last moved (kept after an undo: the record says it was).
    'top_ts': 'REAL', 'moved_ts': 'REAL',
    # ``run --after`` (``after_states``): ``after`` the jobs it waits for (ids, JSON), ``after_ok`` 1 when each must
    # have completed, ``ready_ts`` when the last of them ended (None while one still runs or waits): its wait counts
    # from then (``score``).
    'after': 'TEXT', 'after_ok': 'INTEGER', 'ready_ts': 'REAL',
    # A training's steps a second (``jobspeed``, round40.md "Steps a second on record"): ``speed`` the tool's last
    # report (``jobs.speed``: steps, the last iteration's, the run's mean and the rollout's rates, its shape), and
    # ``speed_mark`` the wrapper's judgement of it against its normal (``jobspeed.judge``).
    'speed': 'TEXT', 'speed_mark': 'TEXT',
    # A training's health at its last checkpoint (``lab.watch``, HealthWatch): ``jobs.report_health``'s record, its
    # ``HEALTH:`` line (``triforce job wait`` says it when it changes, ``list`` shows it).
    'health': 'TEXT'}
_JSON = ('command', 'work', 'steps', 'progress', 'flags', 'speed', 'speed_mark', 'health', 'after')
_HISTORY_COLUMNS = {'moved': 'INTEGER'}     # added to ``history`` after it was first made: 1 for a moved job
# ``settings``: what every wrapper shares besides the jobs: 'load' (the load average's last reading, ``load_reading``)
# and 'queues' (the text of the queues' configuration last in force, ``load_config``), each with its time.
# ``speed_samples``: a training's time series, one row every ``jobspeed.SAMPLE_SECONDS`` (``jobspeed.sample``): its
# steps, its rates, the load average and the other jobs running then (``others``: their ids, JSON; ``trainings``:
# how many of them were trainings).
SCHEMA = (f"CREATE TABLE IF NOT EXISTS jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, "
          f"{', '.join(f'{name} {kind}' for name, kind in _COLUMNS.items())});"
          "CREATE TABLE IF NOT EXISTS history (job INTEGER, kind TEXT, work TEXT, estimate REAL, actual REAL, "
          "status TEXT, finished_ts REAL);"
          "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT, ts REAL);"
          "CREATE TABLE IF NOT EXISTS speed_samples (job INTEGER, ts REAL, steps REAL, sps REAL, mean REAL, "
          "rollout REAL, rate REAL, load REAL, trainings INTEGER, others TEXT);"
          "CREATE INDEX IF NOT EXISTS jobs_status ON jobs (status);"
          "CREATE INDEX IF NOT EXISTS jobs_finished ON jobs (finished_ts);"
          "CREATE INDEX IF NOT EXISTS speed_samples_job ON speed_samples (job, ts);")


def queue_dir() -> Path:
    """``$TRIFORCE_QUEUE_DIR``, else ``$XDG_STATE_HOME/triforce``, else ``$HOME/.local/state/triforce``."""
    if os.environ.get(QUEUE_DIR_ENV):
        return Path(os.environ[QUEUE_DIR_ENV])
    state = os.environ.get('XDG_STATE_HOME') or os.path.join(os.path.expanduser('~'), '.local', 'state')
    return Path(state) / 'triforce'


def connect(directory: Optional[Path] = None, busy: Optional[float] = None) -> sqlite3.Connection:
    """The queue's database, in autocommit: callers group their decisions in ``transaction``.  A new file gets the
    schema (``setup``); a file that has its tables is never changed here: a table or column this code has and the
    file lacks is added by a wrapper's join alone (Dec 18: a branch's test suite reporting its progress through this
    connection changed the live ``queue.db``'s schema with the branch's code), and until then a row read from it
    has None for the column (``read_jobs``).  ``busy``: the seconds a statement waits for another connection's write
    lock (default ``BUSY_SECONDS``).  A commit is not synced to the disk by itself (``synchronous=NORMAL``, WAL's
    own: a power cut may lose the last commits, never the file; the checkpoints sync), so it doesn't wait on a
    stalled disk with the write lock held: on Nov 30 a commit waiting on its sync under the weekly fstrim kept every
    other wrapper out for over a minute."""
    directory = queue_dir() if directory is None else Path(directory)
    (directory / LOCKS_DIR).mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(directory / DB_NAME, timeout=BUSY_SECONDS if busy is None else busy, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA synchronous=NORMAL')
    if con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'jobs'").fetchone() is None:
        setup(con)
    return con


def setup(con: sqlite3.Connection):
    """The schema: the tables and indexes (``SCHEMA``), and a column this code has and the file lacks added in place
    (a wrapper of older code still running on it never reads the new columns).  A wrapper's join, inside its
    transaction (a locked file is waited out with the wrapper's patience), and a new file's first connection alone:
    nothing that reads the queue or reports into it."""
    for statement in SCHEMA.split(';'):
        if statement.strip():
            con.execute(statement)
    for table, columns in (('jobs', _COLUMNS), ('history', _HISTORY_COLUMNS)):
        have = {row['name'] for row in con.execute(f'PRAGMA table_info({table})')}
        for name, kind in columns.items():
            if name not in have:
                try:
                    con.execute(f'ALTER TABLE {table} ADD COLUMN {name} {kind}')
                except sqlite3.OperationalError:
                    if name not in {row['name'] for row in con.execute(f'PRAGMA table_info({table})')}:
                        raise           # not another connection adding it first (a new file's race)


def reporter(directory: Optional[Path] = None, busy: Optional[float] = None) -> Optional[sqlite3.Connection]:
    """A connection for a job's command to report into its row or read it (``jobs``' reports, a test suite's
    progress, its timing log's job): the queue's file as it is (None when there is none: it is not made), no schema
    statement, no journal mode set.  A statement naming a table or column the file lacks fails, and the caller skips
    its report: a tool of newer code than the queue's reports nothing the queue can't hold, and never changes it."""
    path = (queue_dir() if directory is None else Path(directory)) / DB_NAME
    if not path.is_file():
        return None
    con = sqlite3.connect(f'{path.resolve().as_uri()}?mode=rw', uri=True,
                          timeout=BUSY_SECONDS if busy is None else busy, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA synchronous=NORMAL')
    return con


def locked(error: BaseException) -> bool:
    """Whether ``error`` is SQLite's busy or locked: another connection held the write lock past the busy timeout."""
    return (isinstance(error, sqlite3.OperationalError)
            and (getattr(error, 'sqlite_errorcode', None) or 0) & 0xff in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED))


def begin(con: sqlite3.Connection, patience: float = 0.0, say: Optional[Callable[[str], None]] = None,
          what: str = "the queue's database"):
    """``BEGIN IMMEDIATE``, tried again while the database stays locked (``locked``), for up to ``patience`` seconds
    in all (0: once, the busy timeout alone), pausing a little longer each time (``LOCKED_PAUSES``); past
    ``patience`` the error is raised.  ``say`` (a wrapper's log) hears of it at the first failure, then once every
    ``LOCKED_NOTICE_SECONDS``, and when the database is free again; ``what`` names the file (the run plan's
    ``plan.db`` uses it too)."""
    began = time.monotonic()
    noticed: Optional[float] = None
    pause = LOCKED_PAUSES[0]
    while True:
        try:
            con.execute('BEGIN IMMEDIATE')
        except sqlite3.OperationalError as error:
            waited = time.monotonic() - began
            if not locked(error) or waited >= patience:
                raise
            if say is not None and (noticed is None or time.monotonic() - noticed >= LOCKED_NOTICE_SECONDS):
                say(f"{what} is locked ({error}) for {duration(waited)} now; trying again, for up to "
                    f"{duration(patience)} in all")
                noticed = time.monotonic()
            time.sleep(min(pause, patience - waited))
            pause = min(2 * pause, LOCKED_PAUSES[1])
            continue
        if noticed is not None:
            say(f"{what} is free again after {duration(time.monotonic() - began)}")
        return


@contextmanager
def transaction(con: sqlite3.Connection, patience: float = 0.0, say: Optional[Callable[[str], None]] = None,
                what: str = "the queue's database"):
    """One decision: ``BEGIN IMMEDIATE`` (no other wrapper decides meanwhile; ``begin``: a database locked past the
    busy timeout is tried again for up to ``patience`` seconds) ... ``COMMIT`` (rolled back on error)."""
    begin(con, patience, say, what)
    try:
        yield con
    except BaseException:
        con.execute('ROLLBACK')
        raise
    con.execute('COMMIT')


def lock_path(directory: Path, name: str) -> Path:
    return Path(directory) / LOCKS_DIR / name


def take_lock(path: Path, block: bool = False) -> Optional[int]:
    """An exclusive ``flock`` on ``path`` (created if missing): its file descriptor, None when another holds it."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def lock_free(path: Path) -> bool:
    """Whether nobody holds ``path``'s lock (taken and dropped at once)."""
    fd = take_lock(path)
    if fd is None:
        return False
    os.close(fd)
    return True


def _row(row: sqlite3.Row) -> dict:
    job = dict(row)
    for key in _JSON:
        if job.get(key) is not None:
            job[key] = json.loads(job[key])
    return job


def read_jobs(con: sqlite3.Connection, where: str = '', args: tuple = ()) -> list[dict]:
    """Rows of ``jobs`` (``where``: an SQL condition), as dicts with ``command``, ``work`` and ``steps`` decoded; a
    column of this code the file lacks (no wrapper of this code has joined yet: ``connect``) reads None."""
    rows = con.execute(f"SELECT * FROM jobs {'WHERE ' + where if where else ''} ORDER BY id", args).fetchall()
    missing = dict.fromkeys(set(_COLUMNS).difference(rows[0].keys())) if rows else {}
    return [{**missing, **_row(row)} for row in rows] if missing else [_row(row) for row in rows]


def update(con: sqlite3.Connection, job_id: int, **fields):
    """Sets ``fields`` on a job's row (JSON columns encoded)."""
    if not fields:
        return
    values = [json.dumps(value) if key in _JSON and value is not None else value for key, value in fields.items()]
    con.execute(f"UPDATE jobs SET {', '.join(f'{key} = ?' for key in fields)} WHERE id = ?", (*values, job_id))


def sweep(con: sqlite3.Connection, directory: Path, now: Optional[float] = None) -> list[int]:
    """Marks ``dead`` every live job whose wrapper is gone (its job lock is free) and removes its lock file; returns
    their ids.  Call inside a transaction (a job joins and takes its lock in one, so none is swept while it joins)."""
    now = time.time() if now is None else now
    dead = []
    for row in con.execute("SELECT id FROM jobs WHERE status IN ('queued', 'running')").fetchall():
        if lock_free(lock_path(directory, f"job-{row['id']}")):
            dead.append(row['id'])
    for job_id in dead:
        update(con, job_id, status='dead', finished_ts=now)
        try:
            lock_path(directory, f'job-{job_id}').unlink()
        except OSError:
            pass
    return dead


# ------------------------------------------------------------------------------------------------- the line

def is_training(job: dict) -> bool:
    """A training (``TRAINING_KIND``): ``triforce train`` and ``triforce.lab.train`` announce it, ``run --training``
    declares a script one; at most ``Rules.max_trainings`` run at once and a waiting one goes first."""
    return job.get('kind') == TRAINING_KIND


def is_suite(job: dict) -> bool:
    """A full test suite (``SUITE_KIND``: ``triforce job test`` of the python or rust suite): at most
    ``Rules.max_suites`` run at once."""
    return job.get('kind') == SUITE_KIND


def after_pending(job: dict) -> bool:
    """A waiting job whose ``--after`` jobs have not all ended (its ``ready_ts`` unset): it takes no place."""
    return bool(job.get('after')) and job.get('ready_ts') is None


def score(job: dict, now: float) -> float:
    """A waiting job's score in the jobs lane, lowest first: its estimate less ``AGING`` x the seconds it waited, from
    its join or, with ``--after``, from the end of the last job it waited for (``ready_ts``)."""
    since = job.get('ready_ts') or job.get('queued_ts') or now
    return (job.get('estimate') or 0.0) - AGING * max(0.0, now - since)


def line(jobs: list[dict], lane: str, now: float) -> list[dict]:
    """The queued jobs of ``lane`` in the order they start: the jobs moved to the top first (``move_to_top``), the
    one moved last first; then the jobs whose ``--after`` jobs have ended (or that have none) before those still
    waiting for them (``after_pending``); in the jobs lane the trainings first (``is_training``), each part by score;
    in the tools lane by join time."""
    queued = [job for job in jobs if job.get('status') == 'queued' and job.get('lane') == lane]

    def ahead(job: dict) -> tuple:
        top = job.get('top_ts')
        return (top is None, -(top or 0.0), after_pending(job))
    if lane == TOOLS_LANE:
        return sorted(queued, key=lambda job: (*ahead(job), job['queued_ts'] or 0.0, job['id']))
    return sorted(queued, key=lambda job: (*ahead(job), not is_training(job), score(job, now), job['queued_ts'] or 0.0,
                                           job['id']))


@dataclass
class After:
    """Where a waiting job's ``--after`` stands (``after_states``): ``pending``, the jobs it still waits for, each
    (id, status); ``failed``, why an ``--after-ok`` job will not run (None while it may); ``ready``, when the last of
    its jobs ended (None while one is pending or it failed)."""
    pending: list = field(default_factory=list)
    failed: Optional[str] = None
    ready: Optional[float] = None

    def waits(self, ok: bool) -> str:
        """``waits for #12 (running) and #13 (queued) to end (--after)``."""
        named = ' and '.join(f"#{job_id} ({status})" for job_id, status in self.pending)
        return f"waits for {named} to end (--after{'-ok' if ok else ''})"


def after_states(con: sqlite3.Connection, jobs: list[dict]) -> dict:
    """{job id: ``After``} of the waiting jobs of ``jobs`` that have ``after``.  The first time all of a job's jobs
    are found ended its ``ready_ts`` is set, in its row and in ``jobs``: the latest of their ends, or its own join if
    that is later (every wrapper computes the same).  An ``--after-ok`` job one of whose jobs ended other than
    ``completed`` gets no ``ready_ts``: its own wrapper ends it ``skipped`` (``turn``).  Inside a transaction."""
    waiting = [job for job in jobs if job.get('status') == 'queued' and job.get('after')]
    if not waiting:
        return {}
    ids = sorted({job_id for job in waiting for job_id in job['after']})
    rows = {row['id']: dict(row) for row in con.execute(
        f"SELECT id, status, exit_code, finished_ts FROM jobs WHERE id IN ({', '.join('?' * len(ids))})", ids)}
    states = {}
    for job in waiting:
        named = [rows.get(job_id, {'id': job_id, 'status': 'gone', 'exit_code': None, 'finished_ts': None})
                 for job_id in job['after']]
        state = After(pending=[(row['id'], row['status']) for row in named if row['status'] in LIVE])
        if not state.pending:
            bad = [row for row in named if row['status'] != 'completed'] if job.get('after_ok') else []
            if bad:
                state.failed = ', '.join(f"#{row['id']} {row['status']}"
                                         + ('' if row['exit_code'] is None else f" (exit {row['exit_code']})")
                                         for row in bad)
            else:
                state.ready = job.get('ready_ts') or max([job.get('queued_ts') or 0.0,
                                                          *(row['finished_ts'] or 0.0 for row in named)])
                if job.get('ready_ts') is None:
                    update(con, job['id'], ready_ts=state.ready)
                    job['ready_ts'] = state.ready
        states[job['id']] = state
    return states


class MoveError(ValueError):
    """A job that can't be moved: not in the queue, or not waiting."""


def move_to_top(con: sqlite3.Connection, job_id: int, undo: bool = False, now: Optional[float] = None) -> dict:
    """Moves the waiting job ``job_id`` to the top of its own line (the owner, Nov 23: "a right click in the gui that
    goosed something to the top of the fast or slow queue"), or back to its own place (``undo``); returns its row
    as it now stands.  The jobs line or the tools line, whichever it waits in: the line is reordered (``line``),
    nothing else (nothing running stops, its lane, its estimate and whether it may take the express place stay).
    Several moved jobs: the one moved last first.  ``MoveError`` for a job that isn't in the queue or isn't waiting
    (the error names its status).  One transaction (``triforce job top``, the GUI's menu)."""
    now = time.time() if now is None else now
    with transaction(con):
        rows = read_jobs(con, 'id = ?', (job_id,))
        if not rows:
            raise MoveError(f"job #{job_id} is not in the queue")
        job = rows[0]
        if job.get('status') != 'queued':
            raise MoveError(f"job #{job_id} is {job.get('status')}, not waiting: only a waiting job can be moved")
        fields = {'top_ts': None} if undo else {'top_ts': now, 'moved_ts': now}
        update(con, job_id, **fields)
        job.update(fields)
    return job


# ------------------------------------------------------------------------------------------------ the queues

CONFIG_NAME = 'queues.yaml'     # in the queue's folder, beside queue.db (``config_path``)
TOOLS_QUEUE = 'tools'           # the queue of the builds and test suites (the tools lane), and of nothing else
KEYS = ('name', 'max-parallel', 'max-job-length', 'load-average-max', 'start-every')
RULE_KEYS = ('max-trainings', 'busy-load', 'max-suites')     # the machine's, in the entry without a name (``Rules``)
# The limits, from the machine (20 hardware threads, one GPU whose memory every training shares).  A training runs a
# handful of env processes, a test job 8 pytest workers beside cargo; the queues of Nov 23 held 5 places (2 + 1 + 2
# tools), the default 6.  Eight places in all is already about two jobs' worth of work a core: past that it is a typo,
# not a setting.  A job length under a minute selects nothing (no job is estimated that short), over a day nothing
# either; a load line under 1 never opens, over three times the threads never closes.
MAX_PARALLEL = 4                # a queue's places
MAX_PLACES = 8                  # every queue's places together, the tools' included
JOB_LENGTHS = (60.0, 86400.0)   # max-job-length: 1 minute to 24 hours
LOAD_LINES = (1.0, 60.0)        # load-average-max: 1 to 3 x the 20 threads
# start-every (the owner, Dec 8: a second spare place must not start two jobs together off one low load reading
# and push the load far over its line: "There needs to be a cooldown"): 10 seconds to an hour.
START_EVERY = (10.0, 3600.0)
# The machine's rules (Dec 18): trainings at once 1 to 4 (one GPU), full suites at once 1 to 4 (the tools' places at
# most); busy-load is a load line (``LOAD_LINES``).
RULE_LIMITS = {'max-trainings': (1, 4), 'max-suites': (1, MAX_PARALLEL)}
LOAD_SECONDS = 60.0             # the shared load reading is taken again once it is this old ("a 1 min cadence")
BUSY_GAP_SECONDS = 60.0         # after a start in a queue the busy load holds, the others wait this long (``Gate``)
LOADAVG_FILE = '/proc/loadavg'
LOADAVG_ENV = 'TRIFORCE_LOADAVG'    # another file of /proc/loadavg's form: the tests' made-up load
NAME_RULE = re.compile(r'[a-z][a-z0-9_]{0,19}')
# Not a queue's name: ``job-N`` is a job's own lock file; the others YAML reads as true, false or null.
RESERVED_NAMES = ('job', 'true', 'false', 'yes', 'no', 'on', 'off', 'null')

DEFAULT_TEXT = """\
# The machine's job queues (`triforce job`).  `triforce job queues` shows them as they are in force: what each one
# runs, what waits for it, whether it is open.  Every waiting job reads this file again at each check of its turn
# (once a second): an edit counts once it is saved, nothing to restart.  A file that can't be read or breaks a rule
# below is ignored and says so (`triforce job queues`, `triforce job list`, the waiting jobs, the training GUI); the
# configuration last in force stays.  Without this file the queue runs these same queues.
#
# Each queue: name (lower-case letters, digits and _), max-parallel (how many of its jobs run at once: 1 to 4, and
# 8 places in all), and optionally
#   max-job-length    only a job estimated at or under it, or run with --express, takes it (1m to 24h: 90s, 10m, 1h30m);
#                     a job that takes it by --express is stopped at that length
#   load-average-max  a place of it is given to a job other than a training only while the machine's 1-minute load
#                     average is at or under this line (1 to 60); the load is read once a minute, and once above the
#                     line nothing new but a training starts here until a reading is at or under it again; a job
#                     already running is never stopped
#   start-every       at most one job starts in this queue in that time (10s to 1h: 1m), so several places of a
#                     load-gated queue don't all start off one low reading
# A job tries the queues in this file's order and takes the first free place it may take; the waiting trainings go
# first.  The queue named tools runs the builds and test suites (triforce job build|test|setup) and nothing else.  One
# other queue at least has neither max-job-length nor load-average-max, so that every job can run.
#
# The machine as a whole: the one entry without a name (each key may be left out: these are the defaults)
#   max-trainings     how many trainings run at once, in any places (triforce train, triforce.lab.train, and
#                     triforce job run --training): 1 to 4
#   busy-load         above this 1-minute load average no job but a training starts in tools or in a queue with a
#                     max-job-length or a load-average-max (1 to 60); a queue with neither still starts any job
#   max-suites        how many full test suites (python, rust) run at once in tools: 1 to 4

- name: express
  max-parallel: 1
  max-job-length: 10m

- name: regular
  max-parallel: 2

- name: spare
  max-parallel: 1
  load-average-max: 15

- name: tools
  max-parallel: 2

- max-trainings: 2
  busy-load: 45
  max-suites: 1
"""


class ConfigError(ValueError):
    """A queues file this code refuses; the message names the line, the key and what is allowed."""


def seconds(text) -> Optional[float]:
    """``90s``, ``40m``, ``2h``, ``1h30m`` -> seconds; None for anything else (a bare number has no unit)."""
    parts = re.fullmatch(r'\s*(?:(\d+(?:\.\d+)?)h)?\s*(?:(\d+(?:\.\d+)?)m)?\s*(?:(\d+(?:\.\d+)?)s)?\s*',
                         text if isinstance(text, str) else '')
    if not text or not parts or not any(parts.groups()):
        return None
    hours, minutes, secs = (float(group or 0) for group in parts.groups())
    return hours * 3600 + minutes * 60 + secs


@dataclass(frozen=True)
class Rules:
    """The machine's rules (Dec 18; the queues' entry without a name, each key optional, its default here):
    ``max_trainings`` trainings at most at once (``is_training``), ``busy_load`` the load line of tools and of every
    queue with a limit for a job other than a training (``Queue.busy_load``), ``max_suites`` full test suites at most
    at once (``is_suite``)."""
    max_trainings: int = 2
    busy_load: float = 45.0
    max_suites: int = 1


@dataclass(frozen=True)
class Queue:
    """One queue: ``max_parallel`` places named ``<name>-1`` .. ``<name>-N`` (their lock files); ``max_job_length``
    (seconds; None: any job), ``load_average_max`` (None: no load line of its own), ``start_every`` (seconds: at most
    one start in that time; None: no cooldown) and ``busy_load``, the machine's (``Rules.busy_load``) for tools and a
    queue with a ``max_job_length`` or a ``load_average_max``, None for one with neither (it starts any job at any
    load, so every job can run)."""
    name: str
    max_parallel: int
    max_job_length: Optional[float] = None
    load_average_max: Optional[float] = None
    start_every: Optional[float] = None
    busy_load: Optional[float] = None

    def load_line(self, training: bool = False) -> Optional[float]:
        """The load average above which no job starts here: none for a training (no load line holds one), else the
        lower of the queue's ``load_average_max`` and ``busy_load``."""
        lines = [] if training else [line for line in (self.load_average_max, self.busy_load) if line is not None]
        return min(lines) if lines else None

    def gated(self, training: bool = False) -> bool:
        """Whether a place here waits on the ``Gate`` for such a job (a load line or a cooldown)."""
        return self.load_line(training) is not None or self.start_every is not None

    @property
    def lane(self) -> str:
        return TOOLS_LANE if self.name == TOOLS_QUEUE else JOBS_LANE

    @property
    def open(self) -> bool:
        """A queue that starts any job at any load (the jobs lane, no ``max_job_length``, no ``load_average_max``:
        regular): trainings never hold all its places (``assign``), so every job can run."""
        return self.lane == JOBS_LANE and self.max_job_length is None and self.load_average_max is None

    @property
    def places(self) -> tuple:
        return tuple(f'{self.name}-{index}' for index in range(1, self.max_parallel + 1))

    def takes(self, job: dict) -> bool:
        """Whether ``job`` may take a place here by its length: any job without a ``max_job_length``, else one
        estimated at or under it or run with ``--express`` (a job without an estimate only by the flag)."""
        return self.max_job_length is None or bool(job.get('express')) or (
            job.get('estimate') is not None and job['estimate'] <= self.max_job_length)

    def stops(self, job: dict) -> Optional[float]:
        """The seconds after which ``job`` is stopped in a place here: this queue's ``max_job_length`` for a job that
        takes it by ``--express`` alone (estimated over the length, or not at all: it promised to be that short);
        None otherwise (a job estimated within the length was the queue's own guess, never stopped for it)."""
        if self.max_job_length is None or not job.get('express'):
            return None
        estimate = job.get('estimate')
        return self.max_job_length if estimate is None or estimate > self.max_job_length else None

    def terms(self) -> str:
        """What it runs, in words: ``jobs of 10 minutes or less, or --express (stopped at 10 minutes); a training at
        any load, another job only while the load average is at or under 45``, ``any job at any load``, ``builds and
        test suites, only while the load average is at or under 45``."""
        if self.lane == TOOLS_LANE:
            what = 'builds and test suites'
        elif self.max_job_length is not None:
            what = (f"jobs of {duration(self.max_job_length)} or less, or --express (stopped at "
                    f"{duration(self.max_job_length)})")
        else:
            what = 'any job'
        line = self.load_line()
        if line is None:
            what += ' at any load' if self.lane == JOBS_LANE else ''
        elif self.lane == TOOLS_LANE:
            what += f", only while the load average is at or under {line:g}"
        else:
            what += f"; a training at any load, another job only while the load average is at or under {line:g}"
        return what + ('' if self.start_every is None else f"; one start every {duration(self.start_every)}")


def _scalar(text: str):
    """A YAML plain or quoted scalar: a quoted one is its text; digits an int; digits with a point a float; any
    other text itself."""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in '"\'':
        return text[1:-1]
    if re.fullmatch(r'\d+', text):
        return int(text)
    if re.fullmatch(r'\d+\.\d*|\.\d+', text):
        return float(text)
    return text


def read_entries(text: str) -> list[tuple[int, dict]]:
    """The list of mappings the file is, as YAML's block style writes it (``--init``'s form: ``- name: x`` then
    ``  key: value`` lines, comments after ``#``): [(the entry's first line, {key: (line, value)})].  Anything else
    (another shape, ``{...}`` or ``[...]``, a key twice, a tab in an indent) is a ``ConfigError`` naming its line:
    the queue's code reads it with the standard library alone (the training GUI imports it without the project's
    packages)."""
    entries: list[tuple[int, dict]] = []
    dash = column = None
    for number, raw in enumerate(text.splitlines(), 1):
        comment = re.search(r'(^|\s)#', raw)
        line = (raw[:comment.start()] if comment else raw).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(' '))
        if line[indent] == '\t':
            raise ConfigError(f"line {number}: a tab in the indent: indent with spaces")
        body = line.strip()
        if body == '-' or body.startswith('- '):
            if dash is None:
                dash = indent
            if indent != dash:
                raise ConfigError(f"line {number}: this '-' is at column {indent + 1}, the list's others at "
                                  f"{dash + 1}")
            entries.append((number, {}))
            rest = body[1:]
            body = rest.strip()
            column = indent + 1 + len(rest) - len(rest.lstrip(' ')) if body else None
            if not body:
                continue
        elif not entries or indent <= dash:
            raise ConfigError(f"line {number}: '{body}': the file is a list of queues, each one starting "
                              f"'- name: ...' (as `triforce job queues --init` writes it)")
        elif column is None:
            column = indent
        elif indent != column:
            raise ConfigError(f"line {number}: indented to column {indent + 1}, the queue's other keys to "
                              f"{column + 1}")
        if body[0] in '{[':
            raise ConfigError(f"line {number}: '{body}': one key a line, as `triforce job queues --init` writes them "
                              f"(no {{...}} or [...])")
        match = re.fullmatch(r'([^\s:]+)\s*:(?:\s+(.*))?', body)
        if not match:
            raise ConfigError(f"line {number}: '{body}' is not 'key: value'")
        key, value = match.group(1), (match.group(2) or '').strip()
        if not value:
            raise ConfigError(f"line {number}: {key} has no value")
        if value[0] in '{[&*!|>':
            raise ConfigError(f"line {number}: {key}: a plain value (no {{...}}, [...], anchors or tags)")
        entry = entries[-1][1]
        if key in entry:
            raise ConfigError(f"line {number}: {key} twice in one queue (first on line {entry[key][0]})")
        entry[key] = (number, _scalar(value))
    return entries


def parse_rules(entry: dict) -> Rules:
    """The machine's rules of the entry without a name (``RULE_KEYS``, each optional), or a ``ConfigError`` naming
    the line: ``max-trainings`` and ``max-suites`` whole numbers within ``RULE_LIMITS``, ``busy-load`` a number
    within ``LOAD_LINES``."""
    values = {}
    for key, (low, high) in RULE_LIMITS.items():
        if key in entry:
            number, value = entry[key]
            if not isinstance(value, int) or not low <= value <= high:
                raise ConfigError(f"line {number}: {key} {value}: a whole number from {low} to {high}")
            values[key.replace('-', '_')] = value
    if 'busy-load' in entry:
        number, value = entry['busy-load']
        if not isinstance(value, (int, float)) or not LOAD_LINES[0] <= value <= LOAD_LINES[1]:
            raise ConfigError(f"line {number}: busy-load {value}: a number from {LOAD_LINES[0]:g} to "
                              f"{LOAD_LINES[1]:g} (3 x the machine's 20 threads)")
        values['busy_load'] = float(value)
    return Rules(**values)


def parse_config(text: str) -> 'Config':
    """The queues of a file's text (``Queue``s, in its order) and the machine's rules (``Rules``: its entry without a
    name, else the defaults), or a ``ConfigError`` naming the line, the key and what is allowed: an unknown key; a
    queue's key in the entry without a name or one of the machine's in a queue; two entries without a name; a
    queue without max-parallel; a name that is not lower-case letters, digits and _ (a letter first, at most 20) or
    is one of ``RESERVED_NAMES``; a name twice; max-parallel outside 1 to ``MAX_PARALLEL``; max-job-length not a
    duration (90s, 10m, 1h30m) within ``JOB_LENGTHS``; load-average-max not a number within ``LOAD_LINES``; a tools
    queue with more than name and max-parallel, or none; no other queue without max-job-length and
    load-average-max (a long job could never run); more than ``MAX_PLACES`` places; a rule outside its limits
    (``parse_rules``)."""
    entries = read_entries(text)
    if not any('name' in entry for _, entry in entries):
        raise ConfigError("no queues: the file is a list of them, each one starting '- name: ...'")
    machine = [(start, entry) for start, entry in entries if 'name' not in entry and entry
               and all(key in RULE_KEYS for key in entry)]
    if len(machine) > 1:
        raise ConfigError(f"line {machine[1][0]}: a second entry without a name (the first on line {machine[0][0]}): "
                          f"the machine's keys ({', '.join(RULE_KEYS)}) go in one")
    rules = parse_rules(machine[0][1]) if machine else Rules()
    queues, seen = [], {}
    for start, entry in entries:
        if machine and start == machine[0][0]:
            continue
        for key, (number, _) in entry.items():
            if 'name' not in entry and key in KEYS and any(other in RULE_KEYS for other in entry):
                raise ConfigError(f"line {number}: {key} in the entry without a name: it holds the machine's keys only "
                                  f"({', '.join(RULE_KEYS)}); a queue starts '- name: ...'")
            if key in RULE_KEYS and 'name' in entry:
                raise ConfigError(f"line {number}: {key} is the machine's, not a queue's: it goes in the entry without "
                                  f"a name ('- {key}: ...')")
            if key not in KEYS and key not in RULE_KEYS:
                raise ConfigError(f"line {number}: unknown key '{key}': a queue's keys are {', '.join(KEYS)}; the "
                                  f"machine's (in the entry without a name) {', '.join(RULE_KEYS)}")
        if 'name' not in entry:
            raise ConfigError(f"line {start}: a queue without a name")
        number, name = entry['name']
        if not isinstance(name, str) or not NAME_RULE.fullmatch(name) or name in RESERVED_NAMES:
            raise ConfigError(f"line {number}: name '{name}': lower-case letters, digits and _, a letter first, at "
                              f"most 20, and none of {', '.join(RESERVED_NAMES)}")
        if name in seen:
            raise ConfigError(f"line {number}: a second queue named {name} (the first on line {seen[name]})")
        seen[name] = number
        if 'max-parallel' not in entry:
            raise ConfigError(f"line {start}: queue {name} has no max-parallel (1 to {MAX_PARALLEL})")
        number, parallel = entry['max-parallel']
        if not isinstance(parallel, int) or not 1 <= parallel <= MAX_PARALLEL:
            raise ConfigError(f"line {number}: max-parallel {parallel} for queue {name}: a whole number from 1 to "
                              f"{MAX_PARALLEL}")
        length = load = None
        if 'max-job-length' in entry:
            number, value = entry['max-job-length']
            length = seconds(value)
            if length is None or not JOB_LENGTHS[0] <= length <= JOB_LENGTHS[1]:
                raise ConfigError(f"line {number}: max-job-length {value} for queue {name}: a duration from "
                                  f"{duration(JOB_LENGTHS[0])} to {duration(JOB_LENGTHS[1])} with its unit (90s, "
                                  f"10m, 1h30m)")
        if 'load-average-max' in entry:
            number, value = entry['load-average-max']
            if not isinstance(value, (int, float)) or not LOAD_LINES[0] <= value <= LOAD_LINES[1]:
                raise ConfigError(f"line {number}: load-average-max {value} for queue {name}: a number from "
                                  f"{LOAD_LINES[0]:g} to {LOAD_LINES[1]:g} (3 x the machine's 20 threads)")
            load = float(value)
        every = None
        if 'start-every' in entry:
            number, value = entry['start-every']
            every = seconds(value)
            if every is None or not START_EVERY[0] <= every <= START_EVERY[1]:
                raise ConfigError(f"line {number}: start-every {value} for queue {name}: a duration from "
                                  f"{duration(START_EVERY[0])} to {duration(START_EVERY[1])} with its unit (30s, 1m)")
        if name == TOOLS_QUEUE and (length is not None or load is not None or every is not None):
            raise ConfigError(f"line {start}: queue {TOOLS_QUEUE} takes name and max-parallel only (the builds and "
                              f"test suites are not sorted by length, and the machine's busy-load is their load line)")
        busy = rules.busy_load if name == TOOLS_QUEUE or length is not None or load is not None else None
        queues.append(Queue(name, parallel, length, load, every, busy))
    if TOOLS_QUEUE not in seen:
        raise ConfigError(f"no queue named {TOOLS_QUEUE}: the builds and test suites run there and nowhere else")
    if not any(queue.lane == JOBS_LANE and queue.max_job_length is None and queue.load_average_max is None
               for queue in queues):
        raise ConfigError("every queue but tools has max-job-length or load-average-max: one at least has neither, "
                          "or a long job could wait forever")
    total = sum(queue.max_parallel for queue in queues)
    if total > MAX_PLACES:
        raise ConfigError(f"{total} places in all (the max-parallel added up): at most {MAX_PLACES}")
    return Config(tuple(queues), rules=rules)


@dataclass
class Config:
    """The queues in force (``load_config``): ``queues`` in the file's order and the machine's ``rules``; ``path``,
    the file; ``source``: 'file' (it), 'default' (no file, or a file ignored with nothing kept but the default),
    'last good' (the file ignored, the configuration last in force kept, taken at ``since``); ``ignored``: why the
    file is ignored (None while it isn't)."""
    queues: tuple
    path: Optional[Path] = None
    source: str = 'default'
    ignored: Optional[str] = None
    since: Optional[float] = None
    rules: Rules = field(default_factory=Rules)

    def lane(self, lane: str) -> list:
        return [queue for queue in self.queues if queue.lane == lane]

    def places(self, lane: str) -> tuple:
        return tuple(place for queue in self.lane(lane) for place in queue.places)

    def where(self) -> str:
        """Where the queues in force come from, in words."""
        if self.source == 'file':
            return str(self.path)
        if self.source == 'last good':
            return f"the configuration last in force, taken {(iso(self.since) or '?')[:19]}"
        return f"the default ({self.path} is ignored)" if self.ignored else (
            f"the default (there is no {self.path}; `triforce job queues --init` writes it)")

    def warning(self) -> Optional[str]:
        """``/x/queues.yaml is ignored (line 7: ...): the configuration last in force stays``; None while the file
        is read (or there is none)."""
        if self.ignored is None:
            return None
        kept = 'the configuration last in force stays' if self.source == 'last good' else 'the default stays in force'
        return f"{self.path} is ignored ({self.ignored}): {kept}"

    def training_places(self) -> int:
        """How many trainings can run at once in these queues: every place of a queue a training takes first (a
        long-job queue with a load line, which holds no training: spare), and those of the open queues (``open``)
        but one, which stays for the other jobs (``assign``; all of them while there is only one)."""
        gated = sum(queue.max_parallel for queue in self.lane(JOBS_LANE)
                    if queue.max_job_length is None and not queue.open)
        opened = sum(queue.max_parallel for queue in self.lane(JOBS_LANE) if queue.open)
        return gated + opened - (1 if opened > 1 else 0)

    @property
    def max_trainings(self) -> int:
        """The trainings that may run at once: ``Rules.max_trainings``, no more than ``training_places`` allow."""
        return min(self.rules.max_trainings, self.training_places())

    def longest(self) -> Optional[float]:
        """The longest ``max_job_length`` of the jobs lane (None: no queue has one)."""
        return max((queue.max_job_length for queue in self.lane(JOBS_LANE) if queue.max_job_length is not None),
                   default=None)


DEFAULT_CONFIG = parse_config(DEFAULT_TEXT)
DEFAULT_QUEUES = DEFAULT_CONFIG.queues


def config_path(directory: Optional[Path] = None) -> Path:
    """The queues' file: ``queues.yaml`` in the queue's folder (``queue_dir``), one for the machine whatever checkout
    reads it, and a test's queue folder (``$TRIFORCE_QUEUE_DIR``) has its own."""
    return Path(directory or queue_dir()) / CONFIG_NAME


def _keep(con: Optional[sqlite3.Connection], text: str):
    """Records ``text`` as the configuration in force (``settings`` 'queues') when it differs from the one kept."""
    if con is None:
        return
    row = con.execute("SELECT value FROM settings WHERE key = 'queues'").fetchone()
    if row is None or row['value'] != text:
        con.execute("INSERT OR REPLACE INTO settings (key, value, ts) VALUES ('queues', ?, ?)", (text, time.time()))


def load_config(directory: Optional[Path] = None, con: Optional[sqlite3.Connection] = None) -> Config:
    """The queues in force now: the file's (``config_path``) when it reads and passes ``parse_config``; the default
    without a file; and with a file that can't be read or is refused, the configuration last in force (kept in the
    database by every read that found one, so every wrapper keeps the same), else the default, with why
    (``Config.ignored``).  A refused file never stops the queue nor opens it wider than it was.  ``con`` (inside a
    transaction) keeps and finds the last good one; without it a refused file falls back to the default."""
    path = config_path(directory)
    problem = None
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        text = None
    except (OSError, UnicodeError) as error:
        text, problem = None, f"it can't be read: {getattr(error, 'strerror', None) or error}"
    if text is not None:
        try:
            parsed = parse_config(text)
        except ConfigError as error:
            problem = str(error)
        else:
            _keep(con, text)
            return Config(parsed.queues, path, 'file', rules=parsed.rules)
    if problem is None:
        _keep(con, DEFAULT_TEXT)
        return Config(DEFAULT_QUEUES, path, rules=DEFAULT_CONFIG.rules)
    kept = None if con is None else con.execute("SELECT value, ts FROM settings WHERE key = 'queues'").fetchone()
    if kept is not None and kept['value'] != DEFAULT_TEXT:
        try:
            parsed = parse_config(kept['value'])
            return Config(parsed.queues, path, 'last good', problem, kept['ts'], parsed.rules)
        except ConfigError:
            pass
    return Config(DEFAULT_QUEUES, path, 'default', problem, rules=DEFAULT_CONFIG.rules)


def write_default_config(directory: Optional[Path] = None) -> Path:
    """Writes ``DEFAULT_TEXT`` as the queues' file (``triforce job queues --init``) and returns its path;
    ``FileExistsError`` when there is one (never overwritten).  Written aside and linked into place: no wrapper
    reads half of it."""
    path = config_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(f'.{path.name}.{os.getpid()}')
    scratch.write_text(DEFAULT_TEXT, encoding='utf-8')
    try:
        os.link(scratch, path)
    finally:
        scratch.unlink()
    return path


def read_load() -> Optional[float]:
    """The machine's 1-minute load average: the first number of ``/proc/loadavg`` (``$TRIFORCE_LOADAVG``: another
    file of that form); None when it can't be read."""
    try:
        return float(Path(os.environ.get(LOADAVG_ENV) or LOADAVG_FILE).read_text(encoding='utf-8').split()[0])
    except (OSError, ValueError, IndexError):
        return None


def load_reading(con: sqlite3.Connection, now: float) -> tuple:
    """The load average every wrapper goes by, (value, when read): the reading kept in the database (``settings``
    'load') while it is under ``LOAD_SECONDS`` old, else a new one (``read_load``) kept for the others, so the
    machine is read at most once a minute however many wrappers wait.  Call inside a transaction."""
    row = con.execute("SELECT value, ts FROM settings WHERE key = 'load'").fetchone()
    if row is not None and row['ts'] is not None and 0 <= now - row['ts'] < LOAD_SECONDS:
        return (None if row['value'] is None else float(row['value'])), row['ts']
    value = read_load()
    con.execute("INSERT OR REPLACE INTO settings (key, value, ts) VALUES ('load', ?, ?)", (value, now))
    return value, now


LOAD_UNREAD = "the load average can't be read"
ONE_A_MINUTE = 'one start a minute'
# A tools job (a build, a setup, a suite) that has waited this long, for whatever held it (the load, the suite slot, the
# jobs ahead), is held by the busy load no longer and starts one a minute: the builds and suites every agent needs to
# land anything never wait on the trainings' load without end (the record of Nov 27-Dec 18 holds a stretch of 90
# minutes above load 45).
TOOLS_PATIENCE = 900.0


def waited(job: dict, now: float) -> float:
    """The seconds ``job`` has waited for a place: since it joined, or since its ``--after`` jobs ended."""
    return max(0.0, now - (job.get('ready_ts') or job.get('queued_ts') or now))


class Gate:
    """The gates of one decision: ``closed(queue, job)`` says why a gated queue is closed to ``job`` (None: a job
    other than a training that has just joined), None while it is open or has no gate for it.

    - The load line (the owner's rule, Nov 24; ``Queue.load_line``: a queue's ``load_average_max`` and the machine's
      ``busy_load``, never a training's): above the line nothing new starts there, work running finishes, and it
      opens again once a reading is at or under the line; the reading is taken once, and only when a load-gated queue
      is asked about.  A tools job that has waited ``TOOLS_PATIENCE`` is held by the busy load no longer.
    - One start a minute (Dec 18): once a job has started in a queue the busy load holds (``busy_start``), no other
      job but a training starts in one for ``BUSY_GAP_SECONDS``, the time the 1-minute load average takes to see it, so
      a reading of 34 never starts a suite, a build and a read together.
    - The cooldown (the owner, Dec 8, ``start-every``): closed to every job while a job of the queue was admitted
      less than ``start_every`` ago, so its places don't all start off one low reading."""

    def __init__(self, con: sqlite3.Connection, now: float, config: Optional[Config] = None):
        self.con, self.now = con, now
        self.config = DEFAULT_CONFIG if config is None else config
        self.reading: Optional[tuple] = None
        self.busy: Optional[list] = None

    def read(self) -> tuple:
        """The load reading of this decision (``load_reading``), taken at the first ask."""
        if self.reading is None:
            self.reading = load_reading(self.con, self.now)
        return self.reading

    def busy_start(self) -> Optional[float]:
        """When a job last started in a place of a queue the busy load holds, within ``BUSY_GAP_SECONDS`` (None: none
        did), read once a decision (``assign`` marks a start of its own, ``BUSY``).  A job started since then still
        runs or has ended since, so the indexes on ``finished_ts`` bound the read, not the whole record."""
        if self.busy is None:
            places = [place for queue in self.config.queues if queue.busy_load is not None for place in queue.places]
            row = None if not places else self.con.execute(
                f"SELECT MAX(admitted_ts) AS last FROM jobs WHERE (finished_ts IS NULL OR finished_ts >= ?) "
                f"AND place IN ({', '.join('?' * len(places))})", (self.now - BUSY_GAP_SECONDS, *places)).fetchone()
            self.busy = [None if row is None else row['last']]
        return self.busy[0]

    def closed(self, queue: Queue, job: Optional[dict] = None) -> Optional[str]:
        training = job is not None and is_training(job)
        line = queue.load_line(training)
        if queue.lane == TOOLS_LANE and job is not None and waited(job, self.now) >= TOOLS_PATIENCE:
            line = queue.load_average_max        # held long enough: the busy load holds it no longer
        if line is not None:
            value = self.read()[0]
            if value is None:
                return LOAD_UNREAD
            if value > line:
                return f"load {value:.1f} above {line:g}"
        if queue.start_every is not None:
            row = self.con.execute("SELECT MAX(admitted_ts) AS last FROM jobs WHERE place LIKE ?",
                                   (f'{queue.name}-%',)).fetchone()
            last = row['last'] if row is not None else None
            if last is not None and 0 <= self.now - last < queue.start_every:
                return (f"one start every {duration(queue.start_every)}: the last "
                        f"{duration(max(1.0, self.now - last))} ago")
        if queue.busy_load is not None and not training:
            last = self.busy_start()
            if last is not None and 0 <= self.now - last < BUSY_GAP_SECONDS:
                return (f"{ONE_A_MINUTE} while the load average sees the last: it started "
                        f"{duration(max(1.0, self.now - last))} ago")
        return None


def by_load(why: Optional[str]) -> bool:
    """Whether a queue is closed by the load (``Gate.closed``'s reason: its line, an unread load, one start a
    minute), not by its cooldown."""
    return bool(why) and (why.startswith(('load ', ONE_A_MINUTE)) or why == LOAD_UNREAD)


def shut(queue: Queue, closed, job: Optional[dict] = None) -> Optional[str]:
    """Why ``queue`` gives ``job`` no place now by ``closed`` (``Gate.closed``); without a gate to ask, a queue gated
    for it is closed (never opened wide for want of a reading)."""
    if not queue.gated(job is not None and is_training(job)):
        return None
    return "no gate reading" if closed is None else closed(queue, job)


def options(job: dict, config: Config, lane: Optional[str] = None) -> list:
    """The queues ``job`` may take, in the order it tries them: the configuration's queues of its lane that take it
    (``Queue.takes``), in the file's order; a training tries the others before the open ones (``Queue.open``: spare
    before regular under the owner's file), so it takes the place no load line holds from it and leaves the open
    ones to the jobs that only they take."""
    lane = lane or job.get('lane') or JOBS_LANE
    queues = [queue for queue in config.queues if queue.lane == lane and queue.takes(job)]
    return sorted(queues, key=lambda queue: queue.open) if is_training(job) else queues


def free_places(directory: Path, jobs: list[dict], lane: str, config: Config) -> list[str]:
    """The configuration's places of ``lane`` neither held by a running row nor locked (a place whose work still runs
    is taken whatever the rows say)."""
    held = {job.get('place') for job in jobs if job.get('status') == 'running'}
    return [place for place in config.places(lane) if place not in held and lock_free(lock_path(directory, place))]


def slot(job: dict, running: list, config: Config) -> Optional[tuple]:
    """For a training or a full suite (``is_training``, ``is_suite``): (its noun, the running jobs of its kind, its
    limit: ``Config.max_trainings``, ``Rules.max_suites``); None for another job."""
    for check, noun, limit in ((is_training, 'training', config.max_trainings),
                               (is_suite, 'full suite', config.rules.max_suites)):
        if check(job):
            return noun, [other for other in running if check(other)], limit
    return None


def slot_full(job: dict, running: list, config: Config) -> bool:
    """Whether ``job`` is a training (a full suite) while its limit of them run."""
    held = slot(job, running, config)
    return held is not None and len(held[1]) >= held[2]


def keeps_open(queue: Queue, place: str, running: list, config: Config) -> bool:
    """Whether a training may take ``place`` of ``queue``: yes outside the open queues; in them only while another of
    their places stays without a training (free, or held by another job), so a long job other than a training always
    has a place it may take at any load (under the owner's file: one regular place).  With a single open place there
    is nothing to keep: a training may take it."""
    opened = {name for other in config.queues if other.open for name in other.places}
    if not queue.open or len(opened) < 2:
        return True
    trained = {job.get('place') for job in running if is_training(job)}
    return len(opened - trained - {place}) >= 1


def assign(ordered: list[dict], free: list[str], lane: str, config: Optional[Config] = None, closed=None,
           running: tuple = ()) -> dict:
    """Which free place each job of the line takes now ({job id: place}): in line order, each the first free place
    of the first queue open to it that it may take (``options``; ``closed``, ``Gate.closed``, says which gated
    queues are closed to which job); a job that gets none waits, and a later one may still get a place it can use.
    A job still waiting for its ``--after`` jobs takes none (``after_pending``); a training takes none while the
    trainings that may run do (``running``: every running job of the machine, and those given a place in this
    decision; ``slot_full``), a full suite likewise, and a training never the last open place without one
    (``keeps_open``).  A queue with a cooldown (``start_every``) gives at most one place in one decision, and the
    queues the busy load holds one in all to the jobs other than trainings (``Gate``: one start a minute)."""
    config = DEFAULT_CONFIG if config is None else config
    free = list(free)
    taken, started = {}, set()
    running = list(running)
    for job in ordered:
        if after_pending(job) or slot_full(job, running, config):
            continue
        training = is_training(job)
        for queue in options(job, config, lane):
            here = [place for place in queue.places if place in free]
            if (not here or shut(queue, closed, job) or (queue.start_every is not None and queue.name in started)
                    or (queue.busy_load is not None and not training and BUSY in started and BUSY_GAP_SECONDS > 0)
                    or (training and not keeps_open(queue, here[0], running, config))):
                continue
            taken[job['id']] = here[0]
            free.remove(here[0])
            started.update({queue.name, *([BUSY] if queue.busy_load is not None else [])})
            running.append({**job, 'place': here[0]})
            break
    return taken


BUSY = ' busy'      # ``assign``'s mark of a start in a queue the busy load holds (no queue's name has a space)


def waits_for(job: dict, config: Config, free: list[str], closed=None, lane: Optional[str] = None,
              running: tuple = (), after: Optional[After] = None) -> tuple:
    """What a waiting job waits for, in the owner's terms, and the short form its state line ends with (``tags``):
    (``waits for #8401 (running) to end (--after)``, ``after #8401``); (``waits for a training slot (2 of 2
    trainings running: #8398, #8399)``, ``training slot``), a full suite's the same (``suite slot``); else each
    queue it may take (``options``) with its places taken of its places, a closed one with why (``waits for a place
    in regular (2 of 2 running); spare is closed: load 22.4 above 15``), short ``load`` when a place it may take is
    free but closed to it by the load, else None.  ``after``: its ``after_states`` entry."""
    if after_pending(job):
        if after is not None and after.failed:
            return f"will not run: {after.failed}, and --after-ok asks each to complete", 'after'
        pending = after.pending if after is not None else [(job_id, '?') for job_id in job['after']]
        return (After(pending).waits(bool(job.get('after_ok'))),
                'after ' + ' '.join(f'#{job_id}' for job_id, _ in pending))
    running = list(running)
    held = slot(job, running, config)
    if held is not None and len(held[1]) >= held[2]:
        noun, busy, limit = held
        return (f"waits for a {noun} slot ({len(busy)} of {limit} {noun}s running: "
                f"{', '.join(f'#{other['id']}' for other in busy)})", f"{noun.split()[-1]} slot")
    open_, closed_, loaded, room = [], [], False, False
    for queue in options(job, config, lane):
        why = shut(queue, closed, job)
        here = [place for place in queue.places if place in free]
        if why:
            closed_.append(f"{queue.name} is closed: {why}")
            loaded = loaded or (by_load(why) and bool(here))
        elif is_training(job) and here and not keeps_open(queue, here[0], running, config):
            closed_.append(f"{queue.name} keeps its last place without a training for the other jobs")
        else:
            room = room or bool(here)
            open_.append(f"{queue.name} ({sum(place not in free for place in queue.places)} of "
                         f"{queue.max_parallel} running)")
    text = f"waits for a place in {' or '.join(open_)}" if open_ else 'waits for a queue to open'
    return '; '.join([text, *closed_]), ('load' if loaded and not room else None)


@dataclass
class Turn:
    """A waiting job's turn: the place it takes now (None: it waits) and its ``queue``, the running jobs in the
    places it may take, the jobs ahead of it in line that may start before it (not those waiting for their
    ``--after`` jobs or a slot), what it waits for (``waits_for``: its words and short form), why the queues' file
    is ignored, if it is, and ``skip``: why an ``--after-ok`` job will never run (its wrapper ends it ``skipped``)."""
    place: Optional[str]
    running: list = field(default_factory=list)
    ahead: list = field(default_factory=list)
    waits: str = ''
    ignored: Optional[str] = None
    queue: Optional[Queue] = None
    hold: Optional[str] = None
    skip: Optional[str] = None

    def reason(self, job: dict) -> str:
        """``waits for a place in regular (2 of 2 running); spare is closed: load 22.4 above 15; estimated 40
        minutes; 2 jobs are running (A, B); 1 job is ahead in line (C)``, then the ignored file's warning."""
        def jobs(entries: list, verb: str) -> str:
            names = ', '.join(label(entry) for entry in entries)
            return f"{len(entries)} job{' is' if len(entries) == 1 else 's are'} {verb} ({names})"
        parts = [self.waits or 'waits for a place']
        if job.get('estimate') is not None:
            parts.append(f"estimated {duration(job['estimate'])}")
        if self.running:
            parts.append(jobs(self.running, 'running'))
        if self.ahead:
            parts.append(jobs(self.ahead, 'ahead in line'))
        if self.ignored:
            parts.append(self.ignored)
        return '; '.join(parts)


def turn(con: sqlite3.Connection, directory: Path, job_id: int, now: Optional[float] = None) -> Turn:
    """``job_id``'s turn now: the dead swept, the queues in force read (``load_config``), the ``--after`` jobs looked
    at (``after_states``), the free places of its lane, the line ordered and the places assigned (the load read only
    if a gated queue is asked about).  Call inside a transaction; the caller takes the place's lock and marks the
    row (or, for a ``skip``, ends it)."""
    now = time.time() if now is None else now
    sweep(con, directory, now)
    jobs = read_jobs(con, "status IN ('queued', 'running')")
    (mine,) = [job for job in jobs if job['id'] == job_id] or [None]
    if mine is None:
        raise LookupError(f"job {job_id} is not in the queue any more")
    config = load_config(directory, con)
    after = after_states(con, jobs).get(job_id)
    if after is not None and after.failed:
        return Turn(None, skip=f"not run: {after.failed}, and --after-ok asks each to complete",
                    ignored=config.warning())
    gate = Gate(con, now, config)
    lane = mine['lane']
    free = free_places(directory, jobs, lane, config)
    ordered = line(jobs, lane, now)
    running = [job for job in jobs if job['status'] == 'running']
    ahead = [job for job in ordered[:next(index for index, job in enumerate(ordered) if job['id'] == job_id)]
             if not after_pending(job) and not slot_full(job, running, config)]
    place = assign(ordered, free, lane, config, gate.closed, running).get(job_id)
    mine_places = {name for queue in options(mine, config) for name in queue.places}
    beside = [job for job in running if job.get('place') in mine_places]
    if place is not None:
        return Turn(place, beside, ahead, '', config.warning(),
                    next(queue for queue in config.queues if place in queue.places))
    waits, hold = waits_for(mine, config, free, gate.closed, None, running, after)
    return Turn(None, beside, ahead, waits, config.warning(), hold=hold)


@dataclass
class Survey:
    """The queues as they stand (``survey``), for ``triforce job queues``, ``triforce job list`` and the training
    GUI: the configuration in force, the live jobs (each waiting one annotated with its ``waits`` and ``hold``:
    ``annotate``), the free places (both lanes), the closed queues ({(name, training): why}: to a training, to a job
    other than a training that has just joined) and the load reading (value, when) if a gated queue asked for it."""
    config: Config
    jobs: list
    free: list
    closed: dict
    load: Optional[tuple] = None

    def shut(self, queue: Queue, training: bool = False) -> Optional[str]:
        return self.closed.get((queue.name, training))

    def taken(self, queue: Queue) -> int:
        return sum(place not in self.free for place in queue.places)

    def running(self, queue: Optional[Queue] = None) -> list:
        """The running jobs, of ``queue``'s places only when given."""
        return [job for job in self.jobs if job['status'] == 'running'
                and (queue is None or job.get('place') in queue.places)]

    def waiting(self, queue: Queue, now: float) -> list:
        """The queued jobs that may take ``queue``, in the order the line starts them."""
        return [job for job in line(self.jobs, queue.lane, now)
                if queue.name in {option.name for option in options(job, self.config)}]

    def strays(self) -> list:
        """Running jobs in a place the configuration doesn't have (an earlier file's)."""
        ours = {place for queue in self.config.queues for place in queue.places}
        return [job for job in self.jobs if job['status'] == 'running' and job.get('place') not in ours]

    def annotate(self, gate: 'Gate', after: dict) -> None:
        """Each waiting job's ``waits`` and ``hold`` (``waits_for`` by ``gate``, its ``after_states`` entry in
        ``after``): ``tags`` ends its state line with the short form.  Inside the survey's transaction."""
        running = self.running()
        for job in self.jobs:
            if job.get('status') == 'queued':
                job['waits'], job['hold'] = waits_for(job, self.config, self.free, gate.closed, None, running,
                                                      after.get(job['id']))

    def waits(self, job: dict) -> str:
        """What ``job`` waits for in words (``annotate``)."""
        return job.get('waits') or ''

    def slots(self) -> list:
        """[(noun, the running jobs of its kind, the limit)]: the machine's trainings and full suites."""
        running = self.running()
        return [('trainings', [job for job in running if is_training(job)], self.config.max_trainings),
                ('full suites', [job for job in running if is_suite(job)], self.config.rules.max_suites)]

    def closing(self, queue: Queue) -> str:
        """`` closed: why`` for a queue closed to the jobs other than trainings, `` closed but to trainings: why``
        when trainings may still start there; '' while open."""
        why = self.shut(queue)
        if not why:
            return ''
        return f" closed{'' if self.shut(queue, True) or queue.lane == TOOLS_LANE else ' but to trainings'}: {why}"

    def summary(self) -> str:
        """``express 1/1 · regular 2/2 · spare 1/1 closed but to trainings: load 32.0 above 15 · tools 1/2 ·
        trainings 2/2 · full suites 0/1``."""
        return ' · '.join([*(f"{queue.name} {self.taken(queue)}/{queue.max_parallel}{self.closing(queue)}"
                             for queue in self.config.queues),
                           *(f"{noun} {len(jobs)}/{limit}" for noun, jobs, limit in self.slots())])

    def rules_lines(self) -> list[str]:
        """The machine's rules in force, by their keys (the file's entry without a name; the defaults without it),
        with the trainings and full suites running."""
        rules, config = self.config.rules, self.config
        busy = [queue.name for queue in config.queues if queue.busy_load is not None]
        trainings = (f"max-trainings {rules.max_trainings}" if config.max_trainings == rules.max_trainings else
                     f"max-trainings {rules.max_trainings}, of which these queues hold {config.max_trainings} (a "
                     f"training never takes the last open place without one)")
        out = [f"the machine (the entry without a name: - max-trainings: {rules.max_trainings} / busy-load: "
               f"{rules.busy_load:g} / max-suites: {rules.max_suites}): {trainings}; busy-load {rules.busy_load:g}: "
               f"above it only trainings start in {', '.join(busy) or 'no queue'}, and under it one job a minute; "
               f"max-suites {rules.max_suites}"]
        for noun, jobs, limit in self.slots():
            out.append(f"  {noun}: {len(jobs)} of at most {limit} running"
                       + (f" ({', '.join(label(job) for job in jobs)})" if jobs else ''))
        return out

    def lines(self, now: float) -> list[str]:
        """``triforce job queues``: where the queues come from (and the ignored file's warning), the load reading,
        then each queue with what it runs, whether it is open (if not, why), its places taken, the jobs running
        and waiting for it; the machine's rules with the trainings and full suites running; the running jobs
        outside the queues; each line's waiting jobs in the order they start, with what each waits for."""
        out = [f"queues: {self.config.where()}"]
        if self.config.warning():
            out.append(f"WARNING: {self.config.warning()}")
        if self.load is not None:
            value, when = self.load
            out.append(f"load average: {'unreadable' if value is None else f'{value:.1f}'}, read "
                       f"{(iso(when) or '?')[11:19]} (read again once it is {duration(LOAD_SECONDS)} old)")
        width = max(len(queue.name) for queue in self.config.queues)
        for queue in self.config.queues:
            state = self.closing(queue).strip().replace('closed', 'CLOSED', 1) or 'open'
            places = f"{queue.max_parallel} place{'s' if queue.max_parallel > 1 else ''}"
            out.append(f"  {queue.name:{width}s}  {places}, {queue.terms()}: {state}, {self.taken(queue)} of "
                       f"{queue.max_parallel} running")
            for job in self.running(queue):
                out.append(f"  {'':{width}s}    running: {label(job)}  {tags(job, now, config=self.config)}")
            waiting = self.waiting(queue, now)
            if waiting:
                out.append(f"  {'':{width}s}    waiting for it: {', '.join(f'#{job['id']}' for job in waiting)}")
        out += self.rules_lines()
        for job in self.strays():
            out.append(f"  outside these queues (an earlier file's place): {label(job)} in {job.get('place')}")
        for lane in (JOBS_LANE, TOOLS_LANE):
            ordered = line(self.jobs, lane, now)
            out.append(f"the {lane} line{', in the order it starts:' if ordered else ': empty'}")
            for job, place in numbered(ordered):
                out.append(f"  {f'{place:2d}.' if place else ' -.'} {label(job)}  {tags(job, now, place, self.config)}")
                out.append(f"      {self.waits(job)}")
        return out


def survey(con: sqlite3.Connection, directory: Path, now: float, jobs: Optional[list] = None) -> Survey:
    """The queues as they stand now (``Survey``, each waiting job annotated: ``Survey.annotate``); ``jobs``: the
    queue's rows already read (the live ones are kept, and annotated in place), else read here.  Call inside a
    transaction, after a ``sweep``: it keeps the configuration, sets a ready ``--after`` job's ``ready_ts``
    (``after_states``) and may take the load reading (a gated queue's state is shown)."""
    jobs = (read_jobs(con, "status IN ('queued', 'running')") if jobs is None
            else [job for job in jobs if job.get('status') in LIVE])
    config = load_config(directory, con)
    after = after_states(con, jobs)
    gate = Gate(con, now, config)
    free = [*free_places(directory, jobs, JOBS_LANE, config), *free_places(directory, jobs, TOOLS_LANE, config)]
    closed = {(queue.name, training): why for queue in config.queues for training in (False, True)
              if (why := gate.closed(queue, {'kind': TRAINING_KIND} if training else None))}
    state = Survey(config, jobs, free, closed, gate.reading)
    state.annotate(gate, after)
    return state


# ------------------------------------------------------------------------------------------------ estimates

def _units(work: dict) -> dict:
    """``work``'s amounts by unit (its ``chains`` aside)."""
    return {unit: amount for unit, amount in work.items() if unit in UNITS}


def rates(history: list[dict]) -> dict:
    """Seconds per unit of work, refitted from ``history`` rows (``read_history``): per unit, over the
    ``RATE_WINDOW`` latest completed jobs that did some of it, the seconds they ran less what their other work takes
    at the other units' rates (those of jobs that did only that unit, else ``DEFAULT_RATES``), divided by the amount
    they did (a total, so a big job weighs as its size; Nov 22: small chains' start-up made a median 6x the rate of
    big chains).  ``DEFAULT_RATES`` where nothing finished yet."""
    done = sorted(({**row, 'work': _units(row['work'])} for row in history
                   if row.get('status') == 'completed' and (row.get('actual') or 0) > 0
                   and isinstance(row.get('work'), dict) and _units(row['work'])
                   and all((amount or 0) > 0 for amount in _units(row['work']).values())),
                  key=lambda row: row.get('finished_ts') or 0.0, reverse=True)

    def total(samples: list, default: float) -> float:
        amount = sum(a for _, a in samples)
        return sum(s for s, _ in samples) / amount if amount else default
    pure = {unit: total([(row['actual'], row['work'][unit]) for row in done if set(row['work']) == {unit}]
                        [:RATE_WINDOW], DEFAULT_RATES[unit]) for unit in UNITS}
    result = {}
    for unit in UNITS:
        samples = []
        for row in (row for row in done if unit in row['work']):
            rest = sum(amount * pure[other] for other, amount in row['work'].items() if other != unit)
            if row['actual'] > rest:
                samples.append((row['actual'] - rest, row['work'][unit]))
            if len(samples) == RATE_WINDOW:
                break
        result[unit] = total(samples, DEFAULT_RATES[unit])
    return result


@dataclass
class ChainModel:
    """What the history says chains take: ``shapes``, shape -> run-seconds, and ``steps``, shape -> the route steps
    it asks for (``chain_model``)."""
    shapes: dict = field(default_factory=dict)
    steps: dict = field(default_factory=dict)

    def run_seconds(self, chain: dict) -> Optional[float]:
        """One run of ``chain``: its shape's, else the learned shape nearest in steps asked (of its own route when
        one is known) scaled by the square root of the steps' ratio; None when nothing is learned.  A rule of
        thumb for a shape's first run only (runs die on the way, so time grows slower than the steps asked: 18
        steps of Dungeon 3 take 22 s a run, 229 steps to the route's end 76 s).  Backtest, Nov 24, each chain from
        the history before it: the 10 chains of an unseen shape were off by a typical 4.8x with it, 5.1x at the
        rate per asked step (worst 40x both); the 46 of a seen shape 1.6x.  It is the seen shape that is right."""
        shape, asked = chain.get('shape') or '', chain.get('steps') or 0
        if shape in self.shapes:
            return self.shapes[shape]
        known = [name for name in self.shapes if self.steps.get(name)]
        if not known or asked <= 0:
            return None
        route = shape.split(':')[0]
        known = [name for name in known if name.split(':')[0] == route] or known
        nearest = min(known, key=lambda name: (abs(math.log(asked / self.steps[name])), name))
        return self.shapes[nearest] * math.sqrt(asked / self.steps[nearest])

    def seconds(self, chain: dict) -> Optional[float]:
        """One chain's seconds (``runner.chain_entry``), None when no chain has been learned at all."""
        per_run = self.run_seconds(chain)
        if per_run is None:
            return None
        return CHAIN_START_SECONDS + (chain.get('runs') or 0) * per_run / chain_lanes(chain)


def chain_model(history: list[dict]) -> ChainModel:
    """The chains of ``history`` (rows whose work's ``chains`` carry the ``seconds`` they took: ``chain_seconds``,
    recorded when the job ended) as run-seconds, ``(seconds - CHAIN_START_SECONDS) x lanes / runs``
    (``chain_lanes``); per shape the median of its ``SHAPE_WINDOW`` latest.  Chains of fewer than
    ``SHAPE_MIN_RUNS`` runs are left out (smokes)."""
    samples: dict = {}
    steps: dict = {}
    for row in sorted(history, key=lambda row: row.get('finished_ts') or 0.0):
        for chain in ((row.get('work') or {}).get('chains') or []) if isinstance(row.get('work'), dict) else []:
            if chain.get('seconds') is None or not chain.get('shape') or (chain.get('runs') or 0) < SHAPE_MIN_RUNS:
                continue
            per_run = (chain['seconds'] - CHAIN_START_SECONDS) * chain_lanes(chain) / chain['runs']
            samples.setdefault(chain['shape'], []).append(max(0.05, per_run))
            steps[chain['shape']] = chain.get('steps') or 0
    return ChainModel({shape: statistics.median(values[-SHAPE_WINDOW:]) for shape, values in samples.items()}, steps)


def estimate(work: Optional[dict], unit_rates: dict, model: Optional[ChainModel] = None) -> float:
    """Seconds ``work`` is expected to take at ``unit_rates``; its ``chains`` by ``model`` where it knows them
    (the rest of the chain steps at the unit rate, as for a chain it can't place); 0 for no work."""
    work = work or {}
    amounts = _units(work)
    seconds = 0.0
    for chain in work.get('chains') or []:
        known = None if model is None else model.seconds(chain)
        if known is not None:
            seconds += known
            asked = (chain.get('runs') or 0) * (chain.get('steps') or 0)
            amounts['chain_steps'] = max(0, amounts.get('chain_steps', 0) - asked)
    return float(seconds + sum(amount * unit_rates[unit] for unit, amount in amounts.items() if unit in unit_rates))


def chain_seconds(work: Optional[dict], actual: Optional[float], status: str, plan: Optional[dict]) -> Optional[dict]:
    """``work`` with the ``seconds`` each of its ``chains`` took, as the history keeps it (``chain_model``): a job of
    one chain that completed took ``actual``; a batch's chains (by entry ``name``) took their plan entry's
    ``wall_seconds`` when that entry ended ``ok``, whatever the batch did after (an interrupted batch's finished
    entries count).  A chain without a measure keeps none."""
    if not isinstance(work, dict) or not work.get('chains'):
        return work
    chains = [dict(chain) for chain in work['chains']]
    entries = {run.get('name'): run for run in (plan or {}).get('runs') or [] if isinstance(run, dict)}
    for chain in chains:
        entry = entries.get(chain.get('name'))
        if entry is not None and entry.get('status') == 'ok' and entry.get('wall_seconds'):
            chain['seconds'] = float(entry['wall_seconds'])
        elif len(chains) == 1 and status == 'completed' and actual:
            chain['seconds'] = float(actual)
    return {**work, 'chains': chains}


def estimate_now(con: sqlite3.Connection, work: Optional[dict]) -> float:
    """``work``'s estimate from the history as it is now (``rates``, ``chain_model``)."""
    history = read_history(con)
    return estimate(work, rates(history), chain_model(history))


def refresh_estimates(con: sqlite3.Connection) -> int:
    """Recomputes the estimate of every live job whose work names its chains, from the history as it is now, so a
    waiting or running job's estimate follows what the chains that ended since took; returns how many changed.  A
    job announced without ``chains`` (an older tool) keeps the estimate it joined with.  Inside a transaction."""
    history = read_history(con)
    unit_rates, model = rates(history), chain_model(history)
    changed = 0
    for row in con.execute("SELECT id, work, estimate FROM jobs WHERE status IN ('queued', 'running')").fetchall():
        try:
            work = json.loads(row['work']) if row['work'] else None
        except ValueError:
            continue
        if not isinstance(work, dict) or not work.get('chains'):
            continue
        new = round(estimate(work, unit_rates, model), 1)
        if row['estimate'] is None or abs(new - row['estimate']) > 0.5:
            con.execute("UPDATE jobs SET estimate = ? WHERE id = ?", (new, row['id']))
            changed += 1
    return changed


def read_history(con: sqlite3.Connection) -> list[dict]:
    rows = [dict(row) for row in con.execute("SELECT * FROM history ORDER BY finished_ts")]
    for row in rows:
        row['work'] = json.loads(row['work']) if row.get('work') else None
    return rows


def calibration(history: list[dict]) -> list[dict]:
    """Per kind, over its ``RATE_WINDOW`` latest completed jobs with an estimate: how many, the median of actual /
    estimate and the worst (furthest from 1)."""
    kinds: dict[str, list] = {}
    for row in sorted(history, key=lambda row: row.get('finished_ts') or 0.0, reverse=True):
        if row.get('status') == 'completed' and (row.get('estimate') or 0) > 0 and row.get('actual') is not None:
            samples = kinds.setdefault(row['kind'] or '?', [])
            if len(samples) < RATE_WINDOW:
                samples.append(row['actual'] / row['estimate'])
    return [{'kind': kind, 'jobs': len(ratios), 'median': statistics.median(ratios),
             'worst': max(ratios, key=lambda ratio: max(ratio, 1 / ratio) if ratio > 0 else float('inf'))}
            for kind, ratios in sorted(kinds.items())]


def overrun(job: dict, now: float) -> bool:
    """A running job past ``OVERRUN`` x its estimate."""
    return (job.get('status') == 'running' and (job.get('estimate') or 0) > 0 and job.get('admitted_ts') is not None
            and now - job['admitted_ts'] > OVERRUN * job['estimate'])


def counter_left(report: dict) -> Optional[float]:
    """Seconds one counter of a job (``jobs.progress``) has left at its rate: ``(total - done) / rate`` when it has
    a total and a rate above zero and is not complete; None otherwise.  The GUI's ``job_counters`` and ``time_left``
    both use it, so the queue's card and the run plan agree."""
    done, total, rate = report.get('done') or 0, report.get('total') or None, report.get('rate') or None
    if total is None or not rate or rate <= 0 or done >= total:
        return None
    return (total - done) / rate


def time_left(job: dict, now: float) -> Optional[float]:
    """A job's time left: running, the largest left among its counters that have one (``counter_left``), else its
    estimate less the time it ran (0 past it: ``overrun`` shows the rest), else None; queued, its estimate (once it
    starts: the wait is the queue's and is not guessed), None without one; ended, 0."""
    status = job.get('status')
    if status == 'running':
        lefts = [left for left in map(counter_left, (job.get('progress') or {}).values()) if left is not None]
        if lefts:
            return max(lefts)
        if job.get('estimate') is None:
            return None
        return max(0.0, job['estimate'] - (now - (job.get('admitted_ts') or now)))
    if status == 'queued':
        return job.get('estimate')
    return 0.0


# ------------------------------------------------------------------------------------------------ the record

QUICK_SECONDS = 120.0                # "always quick": every job of a kind out of the queue this soon after joining
QUICK_JOBS = 3                       # ... over at least this many jobs


def what(command: Optional[list]) -> str:
    """What a command is, without its arguments' values, so jobs of one kind group together: the program and its
    subcommand, module or script (``triforce eval-chain``, ``python scripts/full_runs.py runs250``, ``maturin
    develop``, ``pytest``); a job of several commands (``;`` between them) names each."""
    def one(tokens: list) -> str:
        while tokens and (tokens[0] == 'env' or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*=.*', tokens[0])):
            tokens = tokens[1:]
        if not tokens:
            return '?'
        program, rest = Path(tokens[0]).name, tokens[1:]
        if program.startswith('python'):
            while rest and rest[0].startswith('-') and rest[0] != '-m':
                rest = rest[1:]
            if rest[:1] == ['-m'] and len(rest) > 1:
                program, rest = rest[1], rest[2:]
                if program not in ('triforce', 'triforce.cli'):     # pytest's first word is a folder, not a verb
                    return program
            elif rest:
                script = Path(rest[0])
                program, rest = f"python {'/'.join(script.parts[-2:])}", rest[1:]
        # The first word that is no option (and not --models-dir's value): the subcommand, when it reads like one.
        words = [token for index, token in enumerate(rest)
                 if not token.startswith('-') and (index == 0 or rest[index - 1] != '--models-dir')]
        return f'{program} {words[0]}' if words and re.fullmatch(r'[a-z][a-z0-9-]*', words[0]) else program
    parts, current = [], []
    for token in command or []:
        if token == ';':
            parts.append(current)
            current = []
        else:
            current.append(token)
    return ' ; '.join(one(part) for part in [*parts, current] if part) or '?'


def past(con: sqlite3.Connection, since: Optional[float] = None, agent: Optional[str] = None) -> list[dict]:
    """Every ended job (its row stays for good), oldest first, with what the times say: ``waited`` (queued to
    started), ``ran`` (started to ended), ``total`` (queued to ended), ``lane_ran`` (the queue it ran in, its place's
    name less the number: ``express``, ``regular``, ``spare``, ``tools``; None for a job that never started) and
    ``what`` (``what``).  ``since``: only jobs that ended at or after this time; ``agent``: only that agent's."""
    rows = read_jobs(con, f"status IN ({', '.join('?' * len(ENDED))})"
                     + (" AND finished_ts >= ?" if since is not None else '')
                     + (" AND agent = ?" if agent is not None else ''),
                     (*ENDED, *([since] if since is not None else []), *([agent] if agent is not None else [])))
    for row in rows:
        queued, admitted, finished = row.get('queued_ts'), row.get('admitted_ts'), row.get('finished_ts')
        row['waited'] = None if queued is None else (admitted if admitted is not None else finished or queued) - queued
        row['ran'] = None if admitted is None or finished is None else finished - admitted
        row['total'] = None if queued is None or finished is None else finished - queued
        row['lane_ran'] = (row.get('place') or '').rsplit('-', 1)[0] or None
        row['what'] = what(row.get('command'))
    return sorted(rows, key=lambda row: (row.get('queued_ts') or 0.0, row['id']))


def lane_metrics(rows: list[dict], config: Optional[Config] = None) -> dict:
    """What the record says of the queues (the owner, Nov 23: numbers to look at, nothing acts on them), over ``rows``
    (``past``) and the queues of ``config`` (the default without one): ``express_long``, the completed jobs that ran
    in a queue with a max-job-length longer than it (they should not have been there); ``regular_short``, the
    completed jobs that ran in another jobs queue for the shortest max-job-length or less (they could have been in
    one); ``always_quick``, the kinds of job (``what``) with at least ``QUICK_JOBS`` jobs, every one of them out of
    the queue within ``QUICK_SECONDS`` of joining it (waiting included), each with its count, its longest total and
    its longest wait; ``jobs``, how many completed jobs each queue ran (by its name, those that ran any)."""
    config = DEFAULT_CONFIG if config is None else config
    limits = {queue.name: queue.max_job_length for queue in config.queues if queue.max_job_length is not None}
    shortest = min(limits.values(), default=None)
    unlimited = {queue.name for queue in config.lane(JOBS_LANE) if queue.max_job_length is None}
    done = [row for row in rows if row['status'] == 'completed' and row.get('ran') is not None]
    by_what: dict[str, list] = {}
    for row in rows:
        if row.get('total') is not None and row['status'] in ('completed', 'failed'):
            by_what.setdefault(row['what'], []).append(row)
    quick = [{'what': name, 'jobs': len(group), 'longest': max(row['total'] for row in group),
              'waited': max(row['waited'] or 0.0 for row in group)}
             for name, group in sorted(by_what.items())
             if len(group) >= QUICK_JOBS and all(row['total'] < QUICK_SECONDS for row in group)]
    jobs: dict[str, int] = {}
    for row in done:
        if row['lane_ran']:
            jobs[row['lane_ran']] = jobs.get(row['lane_ran'], 0) + 1
    return {'jobs': jobs,
            'express_long': [row for row in done
                             if row['lane_ran'] in limits and row['ran'] > limits[row['lane_ran']]],
            'regular_short': [row for row in done if row['lane_ran'] in unlimited and shortest is not None
                              and row['ran'] <= shortest],
            'always_quick': quick}


# ------------------------------------------------------------------------------------------------ the texts

def duration(seconds: Optional[float]) -> str:
    """``40 seconds``, ``5 minutes``, ``1 hour 12 minutes``."""
    if seconds is None:
        return '?'
    seconds = max(0.0, float(seconds))

    def unit(count: int, name: str) -> str:
        return f"{count} {name}{'' if count == 1 else 's'}"
    if seconds < 60:
        return unit(int(round(seconds)), 'second')
    minutes = int(round(seconds / 60))
    if minutes < 60:
        return unit(minutes, 'minute')
    hours, minutes = divmod(minutes, 60)
    return unit(hours, 'hour') + (f" {unit(minutes, 'minute')}" if minutes else '')


def short(seconds: Optional[float]) -> str:
    """``40s``, ``5m``, ``1h12m``."""
    if seconds is None:
        return '?'
    seconds = int(max(0.0, seconds))
    if seconds < 60:
        return f'{seconds}s'
    if seconds < 3600:
        return f'{seconds // 60}m'
    return f'{seconds // 3600}h{seconds % 3600 // 60:02d}m'


def safe(text: str) -> str:
    """A name part for a log folder: letters, digits, ``.``, ``_`` and ``-``; anything else a dash."""
    return re.sub(r'[^A-Za-z0-9._-]+', '-', text).strip('-') or 'x'


def job_label(agent: str, task: str, subtask: Optional[str]) -> str:
    """``<agent>-<task>-<subtask>`` sanitised (``safe``): a job's name and its log folders'."""
    return '-'.join(safe(part) for part in (agent, task, subtask) if part)


def label(job: dict) -> str:
    """A job as the line names it: ``#12 agent-task-subtask (kind)``."""
    return f"#{job['id']} {job.get('name') or '?'} ({job.get('kind') or job.get('verb')})"


def headline(job: dict) -> str:
    """The first line of a job's row: ``Agent: A   Task: T   Sub-task: S``."""
    return f"Agent: {job.get('agent') or '?'}   Task: {job.get('task') or '?'}   Sub-task: {job.get('subtask') or '-'}"


MOVED_MARK = 'moved to the top by the owner'    # a waiting job's mark once it was moved (``move_to_top``)


def blocked(job: dict) -> bool:
    """A waiting job held by its ``--after`` jobs or a slot (its ``hold``, ``Survey.annotate``), not by a place or
    the load: it has no place in line, since the jobs behind it may start first."""
    return job.get('hold') not in (None, 'load')


def numbered(ordered: list[dict]) -> list[tuple]:
    """A line (``line``, annotated) as [(job, its place)]: the jobs that may start numbered from 1 in their order, a
    ``blocked`` one None."""
    out, place = [], 0
    for job in ordered:
        place += not blocked(job)
        out.append((job, None if blocked(job) else place))
    return out


def tags(job: dict, now: float, place: Optional[int] = None, config: Optional[Config] = None) -> str:
    """A job's state line: ``RUNNING express 3m of ~8m``, ``RUNNING regular 1h40m of ~40m OVERRUN``,
    ``RUNNING express 3m of ~40m  stops at 10m (--express)``, ``RUNNING tools 2m  step 1/5: build``, ``RUNNING tools
    6m  steps 2-5/5: test python, test asm, ...`` (steps run together), ``queued #2 ~40m waited 12m`` (``queued #2
    express ~5m ...``: the first queue with a max-job-length it may take, by ``config``'s queues, the default's
    without; then what it waits for in short when it isn't a place, ``Survey.annotate``'s ``hold``: ``  waits:
    training slot``, ``  waits: after #8401``, ``  waits: load``; a job held by its ``--after`` jobs or a slot shows
    no place in line: those behind it may start first), or how it ended."""
    config = DEFAULT_CONFIG if config is None else config
    estimate = job.get('estimate')
    tilde = '' if estimate is None else f" of ~{short(estimate)}"
    steps = job.get('steps') or []
    running = [index for index, item in enumerate(steps) if item.get('status') == 'running']
    names = ', '.join(steps[index]['name'] for index in running)
    stepping = ('' if not running else f"  step {running[0] + 1}/{len(steps)}: {names}" if len(running) == 1
                else f"  steps {running[0] + 1}-{running[-1] + 1}/{len(steps)}: {names}")
    if job.get('status') == 'running':
        where = (job.get('place') or '').rsplit('-', 1)[0] or job.get('lane')
        text = f"RUNNING {where} {short(now - (job.get('admitted_ts') or now))}{tilde}{stepping}"
        stop = next((queue.stops(job) for queue in config.queues if job.get('place') in queue.places), None)
        return text + (f"  stops at {short(stop)} (--express)" if stop else '') + ('  OVERRUN' if overrun(job, now)
                                                                                   else '')
    if job.get('status') == 'queued':
        limited = next((queue.name for queue in options(job, config) if queue.max_job_length is not None), None)
        size = '' if estimate is None else (f' {limited}' if limited else '') + f" ~{short(estimate)}"
        at = '' if place is None or blocked(job) else f" #{place}"
        return (f"queued{at}{size} waited {short(now - (job.get('queued_ts') or now))}"
                + (f"  waits: {job['hold']}" if job.get('hold') else '')
                + (f"  {MOVED_MARK}" if job.get('top_ts') is not None else ''))
    ran = (None if job.get('admitted_ts') is None or job.get('finished_ts') is None
           else job['finished_ts'] - job['admitted_ts'])
    code = '' if job.get('exit_code') is None else f" exit {job['exit_code']}"
    return f"{job.get('status')}{code} after {short(ran)}{tilde}" + (f"  {job['result']}" if job.get('result') else '')


BAR_WIDTH = 20


def progress_text(report: dict, job: dict, now: float) -> str:
    """One counter of a job (``jobs.progress``): ``[########------------] 120/250 runs  2.1 runs/s  ~1m left`` when
    the total is known, else ``1234 steps  45.2 steps/s  12m of ~40m``."""
    done, total, unit, rate = report.get('done') or 0, report.get('total'), report.get('unit') or '', report.get('rate')
    speed = '' if not rate else f"  {rate:.3g} {unit}/s"
    number = f"{done:g}" if isinstance(done, (int, float)) else str(done)
    if total:
        filled = int(round(BAR_WIDTH * min(1.0, done / total)))
        left = f"  ~{short((total - done) / rate)} left" if rate and done < total else ''
        return f"[{'#' * filled}{'-' * (BAR_WIDTH - filled)}] {number}/{total:g} {unit}{speed}{left}"
    elapsed = now - (job.get('admitted_ts') or now)
    estimate = '' if job.get('estimate') is None else f" of ~{short(job['estimate'])}"
    return f"{number} {unit}{speed}  {short(elapsed)}{estimate}"


def progress_lines(job: dict, now: float) -> list[str]:
    """A running job's counters, each labelled when it has several; ``no progress data`` (with the elapsed time
    against the estimate) for a running job that reports none and has no steps either (a build's and a suite's
    step is in ``tags``)."""
    reports = job.get('progress') or {}
    if not reports:
        if job.get('status') != 'running' or job.get('steps'):
            return []
        estimate = '' if job.get('estimate') is None else f" of ~{short(job['estimate'])}"
        return [f"no progress data  {short(now - (job.get('admitted_ts') or now))}{estimate}"]
    return [(f"{name}: " if len(reports) > 1 else '') + progress_text(report, job, now)
            for name, report in reports.items()]


FLAG_LEVELS = ('red', 'note')        # a red flag: the run may not be what it claims; a note: worth a look


def flag_lines(job: dict) -> list[str]:
    """A job's flags (``jobs.flag``, the row's ``flags``), one a line: ``RED FLAG module-stale: ...``, ``note
    behind-main: ...``."""
    return [f"{'RED FLAG' if flag.get('level') == 'red' else 'note'} {flag.get('code')}: {flag.get('text')}"
            for flag in job.get('flags') or []]


def describe(job: dict, now: float, place: Optional[int] = None, config: Optional[Config] = None) -> list[str]:
    """A job's row as ``triforce job list`` and the training GUI show it: the headline, the description, the state
    (``tags``, by ``config``'s queues), its flags (``flag_lines``), its progress (``progress_lines``), then what it is
    (verb, and kind where it says more), where it runs and the command."""
    where = job.get('branch') or Path(job.get('checkout') or job.get('cwd') or '?').name
    what = ' '.join(dict.fromkeys(part for part in (job.get('verb'), job.get('kind')) if part))
    return [headline(job), job.get('description') or '', tags(job, now, place, config), *flag_lines(job),
            *progress_lines(job, now), f"{what}  {where}  {' '.join(job.get('command') or [])}".strip()]


def iso(ts: Optional[float]) -> Optional[str]:
    return None if ts is None else datetime.fromtimestamp(ts).astimezone().isoformat(timespec='seconds')


# ------------------------------------------------------------------------------------------- the child process

_PR_SET_PDEATHSIG = 1


def child_setup(nice: int, parent: int):
    """``preexec_fn`` of a job's command: its own process group (the wrapper signals the group), killed when the
    wrapper dies (``PR_SET_PDEATHSIG``), niceness raised to ``nice`` (never lowered)."""
    def setup():
        os.setpgid(0, 0)
        ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, 9, 0, 0, 0)
        if os.getppid() != parent:       # the wrapper died before the line above
            os._exit(1)
        current = os.nice(0)
        if nice > current:
            os.nice(nice - current)
    return setup


def git_facts(cwd: Path) -> dict:
    """``checkout`` (the root), ``branch`` and ``commit_id`` of the git checkout at ``cwd`` (None where unknown)."""
    def git(*args) -> Optional[str]:
        try:
            out = subprocess.run(['git', '-C', str(cwd), *args], capture_output=True, text=True, timeout=10,
                                 check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() or None if out.returncode == 0 else None
    return {'checkout': git('rev-parse', '--show-toplevel'), 'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
            'commit_id': git('rev-parse', '--short', 'HEAD')}


# ------------------------------------------------------------------------------------------- detached units

UNIT_JOB = re.compile(r'^triforce job: #(\d+) ')


def detached_dir() -> Path:
    """Where detached jobs' output is kept (one file a unit, ``triforce job ... --detach``)."""
    return queue_dir() / 'detached'


def unit_job(unit: str) -> Optional[int]:
    """The queue's id of a detached unit's job (its log's first ``triforce job: #ID`` line), None before it joined."""
    try:
        with open(detached_dir() / f'{unit}.log', encoding='utf-8', errors='replace') as file:
            for line in file:
                found = UNIT_JOB.match(line)
                if found:
                    return int(found.group(1))
    except OSError:
        return None
    return None

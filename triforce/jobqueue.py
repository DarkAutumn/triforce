"""The machine's job queue: its database, its record and its words (docs/job-queue.md). ``triforce.jobline`` decides
which job starts next, ``triforce.job`` is the command, ``triforce.jobs`` what a tool does.

Every heavy job on the machine (a training, an evaluation, a chain, a batch, a script), every build and every test
suite goes through ``triforce job``: its wrapper takes the job's place in the line before the command starts, waits for
its turn, runs the command and records how it ended.  The tools themselves never wait (they only tell the wrapper their
work, ``jobs.announce``, and report progress).

State.  One SQLite database, ``queue_dir()/queue.db`` (``$TRIFORCE_QUEUE_DIR``, else ``$XDG_STATE_HOME/triforce``,
else ``$HOME/.local/state/triforce``), in WAL mode; every decision is one ``BEGIN IMMEDIATE`` transaction, so two
wrappers never decide at once, and a wrapper waits out a database another connection keeps locked (``begin``: a
stalled disk ends no wrapper and no job).  ``jobs`` holds one row per job (who: ``agent``, ``task``, ``subtask``,
``description``; what: ``verb``, ``kind``, ``command``, ``work``, ``estimate``; its ``priority`` and the graphics
memory it asked for and took: ``vram``, ``vram_key``, ``gpu_mb``, ``gpu_peak_mb``; where it stands: ``status``,
``place``, the times, ``exit_code``, ``result``; its progress: ``log_dir``, ``plan``, ``steps``); ``history`` one row
per finished job (its kind, work, estimate and the seconds it ran), which the rates are refitted from.  The schema
changes at a wrapper's join alone (``setup``); a job's command reports into its row through ``reporter``, which never
changes it: commands of old checkouts do the same with their own code, so those columns keep their names.

Every row has a ``priority``: the database refuses one without it (``GUARDS``), which is what a wrapper from before the
one line (Dec 26) would write, and refuses to start such a row, so no older code can start a job beside this line.

A job is alive while its lock file, ``locks/job-<id>``, is locked: by its wrapper from its join on, and by the command
once it runs, so a job whose wrapper was killed counts until the last of its processes is gone.  The kernel drops the
lock whatever happened (a kill, a reboot); ``sweep`` marks the dead ones at every decision.  Why no daemon: a server
is one more thing that can be down while the owner is away; a wrapper that dies takes only its own job with it.

Estimates.  A tool's work (``UNITS``: training steps, evaluation episodes, chain route steps) comes from its arguments
(``jobs.announce``, asked before anything loads); its estimate is the work at the rates refitted from ``history``
(``rates``: per unit, over the ``RATE_WINDOW`` latest completed jobs that did some of it).  A chain is estimated by
its shape instead (``chain_model``, the owner, Nov 23: "Fix the estimate [...] It would have been fine if not for
estimating 37 hours"): its seconds per run learned from the last chains of that segment; a segment never seen by
the rate per route step it asks for.  A command the queue can't measure (a script, a golden race, an old version's
tool) is estimated by its ``--timeout``, a build, a setup or a suite by the last ones like it (``typical_seconds``).
``calibration`` compares estimates with what the jobs actually ran, per kind; a running job past ``OVERRUN`` x its
estimate is flagged (``overrun``)."""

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

from .gpu import gigabytes

QUEUE_DIR_ENV = 'TRIFORCE_QUEUE_DIR'
DB_NAME = 'queue.db'
LOCKS_DIR = 'locks'
LIVE = ('queued', 'running')
# ``skipped``: an ``--after-ok`` job whose jobs did not all complete, ended without running (``jobline.after_states``);
# ``over-budget``: a job that needed more graphics memory than it asked for (``gpu.OVER_BUDGET_CODE``).
OVER_BUDGET = 'over-budget'
ENDED = ('completed', 'failed', 'interrupted', 'timeout', OVER_BUDGET, 'dead', 'skipped')
TRAINING_KIND = 'train'              # what the training tools announce
TOOL_VERBS = ('build', 'test', 'setup')     # what every agent needs to land anything: priority 1 by default
POLL_SECONDS = 1.0                   # how often a waiting wrapper checks its turn
UPDATE_SECONDS = 300.0               # how often it says it still waits
RECENT_SECONDS = 3600                # an ended job stays in `job list` and the training GUI's 'finished' this long
OVERRUN = 2.0                        # a running job past this many times its estimate is flagged

URGENT, SHORT, NORMAL = 0, 1, 2      # ``--priority``: needed now; short and holding somebody up; everything else
LOWEST = 65535                       # 3 and more: when there is room
LEADERS = ('lead', 'main', 'owner')  # who may use 0 and change another agent's job (``--agent``, whatever its case)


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
    'kind': 'TEXT', 'command': 'TEXT', 'cwd': 'TEXT', 'checkout': 'TEXT', 'branch': 'TEXT', 'commit_id': 'TEXT',
    'host': 'TEXT', 'pid': 'INTEGER', 'child': 'INTEGER', 'work': 'TEXT', 'estimate': 'REAL', 'timeout': 'REAL',
    'priority': 'INTEGER', 'status': 'TEXT', 'place': 'TEXT',
    'queued_ts': 'REAL', 'admitted_ts': 'REAL', 'finished_ts': 'REAL', 'exit_code': 'INTEGER', 'result': 'TEXT',
    'log_dir': 'TEXT', 'plan': 'TEXT', 'steps': 'TEXT', 'progress': 'TEXT', 'flags': 'TEXT',
    # Graphics memory in megabytes: what the job may take (None: it said it uses no card), the setup its record answers
    # for (``gpu.setup``), and what its processes hold now and held at most (``jobunit.CardWatch``; None: not measured).
    # ``card_short_mb``: what a training would have kept on the card and had no room for (``jobs.card_short``).
    'vram': 'REAL', 'vram_key': 'TEXT', 'gpu_mb': 'REAL', 'gpu_peak_mb': 'REAL', 'card_short_mb': 'REAL',
    # ``run --after`` (``jobline.after_states``): ``after`` the jobs it waits for (ids, JSON), ``after_ok`` 1 when each
    # must have completed, ``ready_ts`` when the last of them ended (None while one still runs or waits).
    'after': 'TEXT', 'after_ok': 'INTEGER', 'ready_ts': 'REAL',
    # A training's steps a second (``jobspeed``, round40.md "Steps a second on record"): ``speed`` the tool's last
    # report (``jobs.speed``: steps, the last iteration's, the run's mean and the rollout's rates, its shape), and
    # ``speed_mark`` the wrapper's judgement of it against its normal (``jobspeed.judge``).
    'speed': 'TEXT', 'speed_mark': 'TEXT',
    # A training's health at its last checkpoint (``lab.watch``, HealthWatch): ``jobs.report_health``'s record, its
    # ``HEALTH:`` line (``triforce job wait`` says it when it changes, ``list`` shows it).
    'health': 'TEXT'}
_JSON = ('command', 'work', 'steps', 'progress', 'flags', 'speed', 'speed_mark', 'health', 'after')
# ``settings``: what every wrapper shares besides the jobs, each with its time: 'queue' (the text of the settings last
# in force, ``jobline.load_config``), 'card' (the card's last reading) and 'offer' (whose turn it is).
# ``speed_samples``: a training's time series, one row every ``jobspeed.SAMPLE_SECONDS`` (``jobspeed.sample``): its
# steps, its rates, the load average and the other jobs running then (``others``: their ids, JSON; ``trainings``:
# how many of them were trainings).
TABLES = (f"CREATE TABLE IF NOT EXISTS jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, "
          f"{', '.join(f'{name} {kind}' for name, kind in _COLUMNS.items())})",
          "CREATE TABLE IF NOT EXISTS history (job INTEGER, kind TEXT, work TEXT, estimate REAL, actual REAL, "
          "status TEXT, finished_ts REAL)",
          "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT, ts REAL)",
          "CREATE TABLE IF NOT EXISTS speed_samples (job INTEGER, ts REAL, steps REAL, sps REAL, mean REAL, "
          "rollout REAL, rate REAL, load REAL, trainings INTEGER, others TEXT)",
          "CREATE INDEX IF NOT EXISTS jobs_status ON jobs (status)",
          "CREATE INDEX IF NOT EXISTS jobs_finished ON jobs (finished_ts)",
          "CREATE INDEX IF NOT EXISTS speed_samples_job ON speed_samples (job, ts)")
OLD_CODE = ("this triforce job is from before the one line with a priority (Dec 26): take main into the checkout, or "
            "use main's own CLI, and queue it with --priority (docs/job-queue.md)")
GUARDS = tuple(
    f"CREATE TRIGGER IF NOT EXISTS {name} BEFORE {event} ON jobs WHEN NEW.priority IS NULL{when} "
    f"BEGIN SELECT RAISE(ABORT, '{OLD_CODE.replace(chr(39), chr(39) * 2)}'); END"
    for name, event, when in (('jobs_join', 'INSERT', ''),
                              ('jobs_start', 'UPDATE OF status', " AND NEW.status = 'running'")))
VERSION = 3                          # the file's ``user_version``: the one line's (a file of the lanes has 0)


class OldQueue(sqlite3.DatabaseError):
    """The queue's file is from before the one line: ``scripts/queue_cutover.py`` changes it, once."""


def queue_dir() -> Path:
    """``$TRIFORCE_QUEUE_DIR``, else ``$XDG_STATE_HOME/triforce``, else ``$HOME/.local/state/triforce``."""
    if os.environ.get(QUEUE_DIR_ENV):
        return Path(os.environ[QUEUE_DIR_ENV])
    state = os.environ.get('XDG_STATE_HOME') or os.path.join(os.path.expanduser('~'), '.local', 'state')
    return Path(state) / 'triforce'


def connect(directory: Optional[Path] = None, busy: Optional[float] = None) -> sqlite3.Connection:
    """The queue's database, in autocommit: callers group their decisions in ``transaction``.  A new file gets the
    schema (``setup``); a file that has its tables is never changed here: a column this code has and the file lacks is
    added by a wrapper's join alone (Dec 18: a branch's test suite reporting its progress through this connection
    changed the live ``queue.db``'s schema with the branch's code), and until then a row read from it has None for the
    column (``read_jobs``).  ``OldQueue`` for a file of the lanes.  ``busy``: the seconds a statement waits for another
    connection's write lock (default ``BUSY_SECONDS``).  A commit is not synced to the disk by itself
    (``synchronous=NORMAL``, WAL's own: a power cut may lose the last commits, never the file; the checkpoints sync),
    so it doesn't wait on a stalled disk with the write lock held: on Nov 30 a commit waiting on its sync under the
    weekly fstrim kept every other wrapper out for over a minute."""
    directory = queue_dir() if directory is None else Path(directory)
    (directory / LOCKS_DIR).mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(directory / DB_NAME, timeout=BUSY_SECONDS if busy is None else busy, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA synchronous=NORMAL')
    if version(con) < VERSION:
        with transaction(con):          # another process may be making the same new file
            if version(con) < VERSION:
                if con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'jobs'").fetchone():
                    raise OldQueue(f"{directory / DB_NAME} is from before the one line with a priority: the lead "
                                   f"changes it once, with scripts/queue_cutover.py (docs/job-queue.md)")
                setup(con)
    return con


def version(con: sqlite3.Connection) -> int:
    return con.execute('PRAGMA user_version').fetchone()[0]


def setup(con: sqlite3.Connection):
    """The schema: the tables, indexes and guards, and a column this code has and the file lacks added in place.  A
    wrapper's join, inside its transaction (a locked file is waited out with the wrapper's patience), a new file's first
    connection and the cutover alone: nothing that reads the queue or reports into it."""
    for statement in TABLES:
        con.execute(statement)
    have = {row['name'] for row in con.execute('PRAGMA table_info(jobs)')}
    for name, kind in _COLUMNS.items():
        if name not in have:
            con.execute(f'ALTER TABLE jobs ADD COLUMN {name} {kind}')
    for statement in GUARDS:
        con.execute(statement)
    if version(con) != VERSION:
        con.execute(f'PRAGMA user_version = {VERSION}')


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


def setting(con: sqlite3.Connection, key: str) -> Optional[tuple]:
    """(value, when it was set) of what the wrappers share under ``key``, None for nothing."""
    row = con.execute("SELECT value, ts FROM settings WHERE key = ?", (key,)).fetchone()
    return None if row is None else (row['value'], row['ts'])


def set_setting(con: sqlite3.Connection, key: str, value: Optional[str], ts: float):
    con.execute("INSERT OR REPLACE INTO settings (key, value, ts) VALUES (?, ?, ?)", (key, value, ts))


ORPHANED = 'orphaned'


def sweep(con: sqlite3.Connection, directory: Path, now: Optional[float] = None) -> list[int]:
    """Marks ``dead`` every live job of which nothing is left (its job lock is free) and removes its lock file; returns
    their ids.  A running job whose wrapper alone is gone (killed with SIGKILL; what its command had started lives on)
    keeps what it takes and gets a red flag.  Call inside a transaction (a job
    joins and takes its lock in one, so none is swept while it joins)."""
    now = time.time() if now is None else now
    dead = []
    for row in con.execute("SELECT id, status, pid, flags FROM jobs WHERE status IN ('queued', 'running')").fetchall():
        if lock_free(lock_path(directory, f"job-{row['id']}")):
            dead.append(row['id'])
        elif row['status'] == 'running' and row['pid'] and not os.path.exists(f"/proc/{row['pid']}"):
            flags = json.loads(row['flags'] or '[]')
            if all(flag['code'] != ORPHANED for flag in flags):
                text = ("its wrapper was killed and what it had started still runs, in its slot and without its "
                        "--timeout: stop those processes by hand")
                update(con, row['id'], flags=[*flags, {'level': 'red', 'code': ORPHANED, 'text': text}])
    for job_id in dead:
        update(con, job_id, status='dead', finished_ts=now)
        try:
            lock_path(directory, f'job-{job_id}').unlink()
        except OSError:
            pass
    return dead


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


def typical_seconds(con: sqlite3.Connection, name: str) -> Optional[float]:
    """The median time of the last completed jobs like a build, a setup or a suite (``name``: its verb, and a suite's
    its suites), None before the first."""
    ran = [row[0] for row in con.execute(
        "SELECT finished_ts - admitted_ts FROM jobs WHERE status = 'completed' AND verb || coalesce(' ' || CASE verb "
        "WHEN 'test' THEN subtask END, '') = ? ORDER BY id DESC LIMIT 5", (name,))]
    return round(statistics.median(ran), 1) if ran else None


# --------------------------------------------------------------------------------------------- graphics memory

RECORDS = 5                          # the latest runs of a setup its need is taken from
HEADROOM = 0.05                      # what a job may take beyond the most a run of its setup took ...
HEADROOM_MB = 256.0                  # ... and at least this: a cache in other pieces
# A stopped training has shown what it needs after this many: 40 of the generation's teachers and PPO runs grew by 0.18
# GB at most after their third iteration, over 200 to 4,700 more (Dec 26).
SETTLED_ITERATIONS = 3
OVER_MB = 128.0                      # a job that held this much more than it asked for did not stay within it


def recorded_need(con: sqlite3.Connection, key: str, most: float) -> Optional[tuple[float, list[int]]]:
    """(the megabytes a job of the setup ``key`` needs, the jobs that say so): over its ``RECORDS`` latest runs that
    completed, or trained ``SETTLED_ITERATIONS``, the most of what each took and the headroom.  A run that stayed within
    what it had asked for needs no more than that; one that had no room for all it keeps on the card needs that room
    too, where all jobs together (``most``) have it.  None without such a run."""
    needs, ids = [], []
    for row in con.execute(
            "SELECT id, vram, gpu_peak_mb, card_short_mb FROM jobs WHERE vram_key = ? AND gpu_peak_mb IS NOT NULL AND "
            "(status = 'completed' OR (status IN ('interrupted', 'timeout') AND json_extract(speed, '$.iterations') >= ?)) "
            "ORDER BY id DESC LIMIT ?", (key, SETTLED_ITERATIONS, RECORDS)):
        peak = row['gpu_peak_mb']
        need = 0.0 if peak <= 0 else peak + max(HEADROOM * peak, HEADROOM_MB)
        if row['vram'] is not None and peak <= row['vram'] + OVER_MB:
            need = min(need, row['vram'])
        if row['card_short_mb'] and need + row['card_short_mb'] <= most:
            need += row['card_short_mb']
        needs.append(need)
        ids.append(row['id'])
    return (math.ceil(round(max(needs) / 102.4, 6)) * 102.4, ids) if needs else None


def unsettled(con: sqlite3.Connection, key: str) -> Optional[tuple[int, int]]:
    """(id, iterations) of the last stopped run of ``key`` that had trained too few iterations to count."""
    row = con.execute("SELECT id, json_extract(speed, '$.iterations') AS done FROM jobs WHERE vram_key = ? AND "
                      "status IN ('interrupted', 'timeout') AND admitted_ts IS NOT NULL ORDER BY id DESC LIMIT 1",
                      (key,)).fetchone()
    done = None if row is None else row['done'] or 0
    return None if done is None or done >= SETTLED_ITERATIONS else (row['id'], done)


# ------------------------------------------------------------------------------------------------ the record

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
    """Every ended job (its row stays for good), oldest first, with what the times say: ``waited`` (from when it could
    start, its join or the end of the last job it was ``--after``, to its start), ``ran`` (started to ended) and
    ``what`` (``what``).  ``since``: only jobs that ended at or after this time; ``agent``: only that agent's."""
    rows = read_jobs(con, f"status IN ({', '.join('?' * len(ENDED))})"
                     + (" AND finished_ts >= ?" if since is not None else '')
                     + (" AND agent = ?" if agent is not None else ''),
                     (*ENDED, *([since] if since is not None else []), *([agent] if agent is not None else [])))
    for row in rows:
        ready, admitted, finished = row.get('ready_ts') or row.get('queued_ts'), row.get('admitted_ts'), \
            row.get('finished_ts')
        row['waited'] = None if ready is None or admitted is None else max(0.0, admitted - ready)
        row['ran'] = None if admitted is None or finished is None else finished - admitted
        row['what'] = what(row.get('command'))
    return rows


def waits_by_number(rows: list[dict]) -> list[dict]:
    """What the line did, by priority (``past``'s rows that started and have one): how many jobs, their median wait, the
    wait nine in ten stayed under, the longest and whose it was."""
    numbers: dict[int, list] = {}
    for row in rows:
        if row.get('priority') is not None and row.get('waited') is not None:
            numbers.setdefault(row['priority'], []).append(row)
    out = []
    for number, group in sorted(numbers.items()):
        waits = sorted(row['waited'] for row in group)
        longest = max(group, key=lambda row: row['waited'])
        out.append({'priority': number, 'jobs': len(group), 'median': statistics.median(waits),
                    'most': waits[math.ceil(0.9 * len(waits)) - 1], 'longest': longest['waited'],
                    'job': longest['id']})
    return out


# ------------------------------------------------------------------------------------------------ the texts

def seconds(text) -> Optional[float]:
    """``90s``, ``40m``, ``2h``, ``1h30m`` -> seconds; None for anything else (a bare number has no unit)."""
    parts = re.fullmatch(r'\s*(?:(\d+(?:\.\d+)?)h)?\s*(?:(\d+(?:\.\d+)?)m)?\s*(?:(\d+(?:\.\d+)?)s)?\s*',
                         text if isinstance(text, str) else '')
    if not text or not parts or not any(parts.groups()):
        return None
    hours, minutes, secs = (float(group or 0) for group in parts.groups())
    return hours * 3600 + minutes * 60 + secs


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


def tags(job: dict, now: float, place: Optional[int] = None) -> str:
    """A job's state line: ``RUNNING regular-2  priority 2  6.6 GB  3m of ~8m``, ``RUNNING fast-1  priority 1  2m of ~4m
    step 1/5: build``, ``... 6m  steps 2-5/5: test python, test asm, ...`` (steps run together), ``queued #2  priority
    2  6.6 GB  ~40m  waited 12m  waits: memory`` (``jobline.annotate``'s ``hold``: slot, load, memory, after #8401; a
    job that waits for its ``--after`` jobs has no place in line), or how it ended."""
    estimate = job.get('estimate')
    tilde = '' if estimate is None else f" of ~{short(estimate)}"
    said = '  '.join(['' if job.get('priority') is None else f"  priority {job['priority']}",
                      *([gigabytes(job['vram'])] if job.get('vram') else [])])
    steps = job.get('steps') or []
    running = [index for index, item in enumerate(steps) if item.get('status') == 'running']
    names = ', '.join(steps[index]['name'] for index in running)
    stepping = ('' if not running else f"  step {running[0] + 1}/{len(steps)}: {names}" if len(running) == 1
                else f"  steps {running[0] + 1}-{running[-1] + 1}/{len(steps)}: {names}")
    if job.get('status') == 'running':
        return (f"RUNNING {job.get('place') or ''}{said}  {short(now - (job.get('admitted_ts') or now))}{tilde}"
                + stepping + ('  OVERRUN' if overrun(job, now) else ''))
    if job.get('status') == 'queued':
        return (f"queued{'' if place is None else f' #{place}'}{said}"
                + ('' if estimate is None else f"  ~{short(estimate)}")
                + f"  waited {short(now - (job.get('queued_ts') or now))}"
                + (f"  waits: {job['hold']}" if job.get('hold') else ''))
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


def describe(job: dict, now: float, place: Optional[int] = None) -> list[str]:
    """A job's row as ``triforce job list`` and the training GUI show it: the headline, the description, the state
    (``tags``), its flags (``flag_lines``), its progress (``progress_lines``), then what it is
    (verb, and kind where it says more), where it runs and the command."""
    where = job.get('branch') or Path(job.get('checkout') or job.get('cwd') or '?').name
    what = ' '.join(dict.fromkeys(part for part in (job.get('verb'), job.get('kind')) if part))
    return [headline(job), job.get('description') or '', tags(job, now, place), *flag_lines(job),
            *progress_lines(job, now), f"{what}  {where}  {' '.join(job.get('command') or [])}".strip()]


def iso(ts: Optional[float]) -> Optional[str]:
    return None if ts is None else datetime.fromtimestamp(ts).astimezone().isoformat(timespec='seconds')


# ------------------------------------------------------------------------------------------- the child process

_PR_SET_PDEATHSIG = 1


def child_setup(parent: int):
    """``preexec_fn`` of a job's command: its own process group (the wrapper signals the group), killed when the
    wrapper dies (``PR_SET_PDEATHSIG``)."""
    def prepare():
        os.setpgid(0, 0)
        ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, 9, 0, 0, 0)
        if os.getppid() != parent:       # the wrapper died before the line above
            os._exit(1)
    return prepare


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

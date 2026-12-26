"""``triforce job``: every heavy job on the machine goes through here (the owner, Nov 23; docs/job-queue.md;
``triforce.jobline`` decides whose turn it is).  Every verb blocks until the work is done; the command's stdout and
stderr pass through untouched and the exit code is the command's (the wrapper's own lines go to stderr, ``triforce job:
...``).  Stopping the wrapper (SIGTERM, SIGINT, SIGHUP) stops the job: forwarded to the command's process group, which
never outlives the wrapper.

    triforce job run --agent A --task T --subtask S --desc "one sentence" [--priority N] [--timeout 40m] [--vram 6G]
                     [--after JOB[,JOB] [--after-ok]] -- COMMAND...
    triforce job golden --agent A --task T --timeout 10m [--subtask S] [--desc ...] [--version V] [-- racer options]
    triforce job build --agent A --task T [--timeout D] [-- maturin options]
    triforce job test SUITE... --agent A --task T [--build] [--timeout D] [-- one suite's options]
                                                  (SUITE: python, asm, check, rust; all = the four)
    triforce job setup BRANCH [--from main] [--agent A] [--frozen-lock]
    triforce job list [--all] [--calibration]           (the line, the slots, the load, the graphics memory)
    triforce job priority ID N --agent A                (another number for a waiting job)
    triforce job history [--since 24h] [--agent A] [--waits] [--json]
    triforce job run|golden|build|test ... --detach     (start outside this shell; prints the job's id)
    triforce job run|golden ... --item ITEM [--answers N]  (link the job to a run plan item, through main's CLI)
    triforce job wait UNIT... [--timeout 30m]           (follow detached jobs; stopping it stops nothing)

``--priority``: 0 needed now (the lead and the owner alone), 1 short and holding somebody up (a ``run`` is stopped
after 30 minutes; builds, suites and setups are 1 by default), 2 normal (the default), 3 and more when there is room.
The lowest number starts first, within a number the one that joined first.

``run`` takes the job's place in the line before the command starts.  A training or evaluation tool of this code
(``jobs.announce``) is asked its work first (a dry call: its arguments are checked, an argument error exits as the
tool's, before any wait) and estimated by the queue's rates; any other command (a script, an old version's tool) needs
``--timeout``, its stated duration and its estimate.  ``--timeout`` stops the command (SIGTERM, then SIGKILL after
``GRACE_SECONDS``) and the job ends ``timeout``.  ``--vram``: the graphics memory it may take; without it the queue
takes the record of the same setup on the same code, and refuses a training that has none (``card_need``).  ``golden``
races the golden path (``zelda-headless.py --golden`` with ``GOLDEN_FLAGS``) for at most ``--timeout``, its estimate;
running out of time is a result ("no golden path in N minutes", exit 0), and every replay it made is archived
(``scripts/archive_replays.py``).  ``build`` and ``test`` run with ``CARGO_BUILD_JOBS`` = ``CARGO_JOBS``; ``test
--build`` is one entry with both steps.  ``setup`` makes a worktree ``../triforce-<branch>``, its venv with exactly
``uv.lock``'s libraries (``triforce.libraries``; a start whose lock is out of date is refused before anything is made,
unless ``--frozen-lock``) and its build, as one entry (with the shared store: no links, the worktree reads the store;
before it: ``roms``, ``trajectories`` and the harvested states linked from the main checkout).
Priority and time limits are the queue's: ``nice``, ``ionice``, ``timeout`` or ``CARGO_BUILD_JOBS=`` after ``--`` are
refused.

This module imports neither ``triforce._native`` nor torch: it works before the first build.
"""

import argparse
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Union

from . import build, gpu, jobline
from . import jobqueue as q
from . import jobs, jobspeed, jobunit, libraries
from .jobs import JOB_ESTIMATE_ENV, JOB_ID_ENV, JOB_LABEL_ENV

CARGO_JOBS = 4
GRACE_SECONDS = 30.0        # after a timeout's or a stop's SIGTERM, the command's group is killed
SKIPPED_CODE = 3            # the exit of an --after-ok job not run because one of its jobs did not complete
DETACH_JOIN_SECONDS = 120.0 # how long --detach waits for its job to join the line (to print its id)
DETACH_POLL_SECONDS = 0.25  # ... looking at its unit's log this often
DETACH_LATE_CODE = 124      # ... and its exit when the job did not join in that time (no id printed; the unit goes on)
PLAN_SECONDS = 30.0         # ``--item``: how long main's `triforce plan` may take to check, link or settle
PLAN_POLL_SECONDS = 1.0     # ... and how often a running job looks whether its link ended (to reap it)
STEP_POLL_SECONDS = 0.25    # how often a job with several commands running looks which of them ended
AFTER_POLLS = 5             # a job that waits for its --after jobs looks this many times less often
WAIT_POLL_SECONDS = 5.0     # how often `triforce job wait` looks whether a detached job ended
WAIT_REPORT_SECONDS = 300.0 # how often `triforce job wait` says a running job's progress and steps a second
WAIT_TAIL_LINES = 40        # how much of a detached job's output `triforce job wait` shows when it ended
DESC_LIMIT = 120
GOLDEN_FLAGS = ('--golden', '--power-on', '--clips', 'on', '--act', 'model', '--parallel', '16')
REFUSED_PROGRAMS = ('nice', 'ionice', 'renice', 'chrt', 'timeout')
REFUSED_ASSIGNMENTS = ('CARGO_BUILD_JOBS=', 'TRIFORCE_JOB_ID=', 'TRIFORCE_JOB_LABEL=', f'{gpu.BUDGET_ENV}=')
OLD_QUEUE_OFF = {'TRIFORCE_NO_WAIT': '1'}   # an old version's own queue code: off under the queue (its --no-wait)
TOOL_COMMANDS = ('train', 'evaluate', 'eval-chain', 'eval-batch', 'select-checkpoint')
TOOL_MODULES = ('triforce.train', 'triforce.evaluate', 'triforce.eval_batch', 'triforce.select_checkpoint',
                'triforce.lab.train', 'triforce.lab.record', 'triforce.lab.bench')
TOOL_SCRIPTS = ('train_round.py', 'full_runs.py', 'zelda-headless.py')
SUITES = ('python', 'asm', 'check', 'rust')     # ``triforce job test``'s suites, in the order they are shown
SUITE_MB = 4608.0                           # the python suite's, until a run is on record (4.3 GB on Dec 26)
TEAM_ENV = 'TRIFORCE_TEAM'                  # store.TEAM_ENV: the team the test suites play (``test_steps``)
MODELS_DIR_ENV = 'TRIFORCE_MODELS_DIR'      # registry.MODELS_DIR_ENV: a models folder, kept when the caller sets it
# The Python suite's processes (pytest-xdist, a test to whichever is free).  Measured Nov 23 on a quiet machine
# (load 3-5): one process 410-433 s; 6 processes 78 s, 8 61 s, 12 71 s.
PYTEST_WORKERS = 8
# The Rust suite: the release-tests profile is release without link-time optimisation (Cargo.toml). The video's
# crates (video/crates/*) build with the workspace but are their own suite (video/DESIGN.md "Ground rules").
CARGO_TEST = ('cargo', 'test', '--profile', 'release-tests', '--workspace', '--features', 'zelda/zcore',
              '--exclude', 'video-render', '--exclude', 'video-py')
TF_BUILD = ('cargo', 'build', '--release', '-p', 'triforce-tools', '--features', 'zelda/zcore')
BUILD_REQUIREMENT = 'maturin>=1.9,<2'     # pyproject.toml's [build-system] requires (a test keeps them equal)


class JobError(Exception):
    """A request the queue refuses (exit 2)."""


def say(text: str):
    print(f"triforce job: {text}", file=sys.stderr, flush=True)


def parse_duration(text: str) -> float:
    """``90s``, ``40m``, ``2h``, ``1h30m`` -> seconds (``jobqueue.seconds``)."""
    total = q.seconds(text)
    if total is None:
        raise argparse.ArgumentTypeError(f"'{text}' is not a duration (90s, 40m, 2h, 1h30m)")
    if total <= 0:
        raise argparse.ArgumentTypeError(f"'{text}' is not a positive duration")
    return total


def parse_memory(text: str) -> float:
    """``6G``, ``6.5G``, ``900M`` -> megabytes (``jobline.memory``)."""
    value = jobline.memory(text)
    if not value:
        raise argparse.ArgumentTypeError(f"'{text}' is not an amount of memory (6G, 6.5G, 900M)")
    return value


def parse_priority(text: str) -> int:
    if not text.isdigit() or int(text) > q.LOWEST:
        raise argparse.ArgumentTypeError(f"'{text}' is not a priority: a whole number from 0 to {q.LOWEST} (0 needed "
                                         f"now, 1 short and holding somebody up, 2 normal, 3 and more when there is "
                                         f"room)")
    return int(text)


def job_ids(text: str) -> list[int]:
    """``12``, ``12,13``, ``#12,#13`` -> [12, 13] (``run --after``)."""
    try:
        ids = [int(part.strip().lstrip('#')) for part in text.split(',') if part.strip()]
    except ValueError:
        ids = []
    if not ids or any(job_id <= 0 for job_id in ids):
        raise argparse.ArgumentTypeError(f"'{text}' is not a job id or ids (12, or 12,13)")
    return ids


def check_description(text: Optional[str]) -> str:
    text = (text or '').strip()
    if not text:
        raise JobError("--desc is required: one sentence saying what this job is for")
    if '\n' in text or len(text) > DESC_LIMIT:
        raise JobError(f"--desc is one sentence of at most {DESC_LIMIT} characters (this one has {len(text)}"
                       f"{' and several lines' if chr(10) in text else ''})")
    return text


def fit_description(text: str) -> str:
    """A generated ``--desc`` (one line) cut to ``DESC_LIMIT`` characters, ``...`` marking the cut: the last guard of
    a tool that writes ``triforce job run`` commands, which should say its meaningful part within the limit itself."""
    text = ' '.join(text.split())
    return text if len(text) <= DESC_LIMIT else text[:DESC_LIMIT - 3].rstrip() + '...'


def check_command(command: list[str], options: bool = False):
    """Refuses a priority, I/O priority, time limit or cargo job count given after ``--``: they are the queue's.
    A command (``run``): the program it starts (after ``env`` and its ``NAME=value`` assignments) must not be one
    of ``REFUSED_PROGRAMS``, and no leading assignment one of ``REFUSED_ASSIGNMENTS``; an argument that merely
    reads ``timeout`` or ``nice`` (``pytest -k timeout``) is the command's own.  ``options`` (what follows ``--``
    of ``build``, ``test`` and ``golden``: the tool's options, no program): only the assignments."""
    if not command and not options:
        raise JobError("no command after --")

    def refuse(token: str):
        raise JobError(f"'{token}' after --: priority, time limits and the cargo job count are the queue's "
                       f"(--priority and --timeout say them; CARGO_BUILD_JOBS is set by the verb)")
    for index, token in enumerate(command):
        if token.startswith(REFUSED_ASSIGNMENTS):
            refuse(token)
        if options or token == 'env' or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*=.*', token) or (
                index and command[0] == 'env' and token.startswith('-')):
            continue
        if Path(token).name in REFUSED_PROGRAMS:
            refuse(token)
        break


def git_root(path: Path) -> Optional[Path]:
    for folder in [path, *path.parents]:
        if (folder / '.git').exists():
            return folder
    return None


def tool_of(command: list[str], cwd: Path) -> Optional[tuple[str, Path]]:
    """(the tool, its checkout) when ``command`` runs a queued entry point (``jobs.announce``) of a checkout whose
    tools announce their work; None for anything else (a script, an old version's tool)."""
    tokens = list(command)
    while tokens and (tokens[0] == 'env' or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*=.*', tokens[0])):
        tokens = tokens[1:]
    if len(tokens) >= 2 and Path(tokens[0]).name == 'uv' and tokens[1] == 'run':
        tokens = tokens[2:]
        while tokens and tokens[0].startswith('-'):
            tokens = tokens[1:]
    if not tokens:
        return None
    program = tokens[0]
    base = Path(program).name
    rest = tokens[1:]
    tool = None
    checkout = None
    if '/.venv/bin/' in program:
        checkout = (cwd / program).resolve().parent.parent.parent if not os.path.isabs(program) else \
            Path(program).parent.parent.parent
    if base in ('triforce', 'tf'):
        while rest and rest[0].startswith('--models-dir'):
            rest = rest[1:] if '=' in rest[0] else rest[2:]
        tool = rest[0] if rest and rest[0] in TOOL_COMMANDS else None
    elif base.startswith('python'):
        while rest and rest[0].startswith('-') and rest[0] != '-m':
            rest = rest[1:]
        if len(rest) >= 2 and rest[0] == '-m':
            module, args = rest[1], rest[2:]
            if module in TOOL_MODULES:
                tool = module
            elif module in ('triforce', 'triforce.cli'):
                while args and args[0].startswith('--models-dir'):
                    args = args[1:] if '=' in args[0] else args[2:]
                tool = args[0] if args and args[0] in TOOL_COMMANDS else None
        elif rest and Path(rest[0]).name in TOOL_SCRIPTS:
            tool = Path(rest[0]).name
            checkout = git_root((cwd / rest[0]).resolve().parent)
    if tool is None:
        return None
    checkout = checkout or git_root(cwd.resolve())
    return (tool, checkout) if checkout is not None and announces(checkout) else None


def ask_work(command: list[str], cwd: Path) -> Union[int, dict]:
    """The dry call: runs ``command`` with ``$TRIFORCE_JOB_ESTIMATE`` set; the tool checks its arguments and writes
    ``{kind, work, name, card}`` before it loads anything.  Returns that dict, else the command's exit code (an argument
    error, or a command that needed no queue: help, a report)."""
    with tempfile.TemporaryDirectory(prefix='triforce-job-') as folder:
        answer = Path(folder) / 'work.json'
        env = {key: value for key, value in os.environ.items() if key != JOB_ID_ENV}
        env[JOB_ESTIMATE_ENV] = str(answer)
        code = subprocess.run(command, cwd=cwd, env=env, check=False).returncode
        if code != 0 or not answer.is_file():
            return code if code >= 0 else 128 - code
        return json.loads(answer.read_text(encoding='utf-8'))


class Step:
    """One command of a job (a build, a test suite), or a Python callable (``setup``'s links); its progress is the
    row's ``steps``.  ``required``: its failure ends the job (the default; a test suite of several is not).
    ``together``: it runs at the same time as the ``together`` steps next to it (the suites of ``test all``), each
    one's output shown whole when all have ended."""

    def __init__(self, name: str, command: Union[list, Callable[[], int]], cwd: Path, env: Optional[dict] = None,
                 required: bool = True, together: bool = False):
        self.name, self.command, self.cwd, self.env = name, command, cwd, env or {}
        self.required, self.together = required, together


class Stopped(Exception):
    """The wrapper was told to stop while it waited."""

    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


class Skipped(Exception):
    """An ``--after-ok`` job whose jobs did not all complete: it ends ``skipped`` without running (``SKIPPED_CODE``);
    the message says which."""


class Wrapper:
    """One job: joins the line (``join``), waits for its turn (``wait``), runs its steps as children and records
    how it ended (``finish``).  Its every write waits out a database another connection keeps locked past the busy
    timeout (``transaction``) for up to ``patience`` seconds (``jobqueue.LOCKED_SECONDS``)."""

    def __init__(self, directory: Optional[Path] = None, patience: Optional[float] = None):
        self.directory = q.queue_dir() if directory is None else Path(directory)
        self.con = q.connect(self.directory)
        self.patience = q.LOCKED_SECONDS if patience is None else patience
        self.id: Optional[int] = None
        self.row: dict = {}
        self.job_fd: Optional[int] = None
        self.config = jobline.Config()                  # the settings its turn was decided by (``wait``)
        self.children: list[subprocess.Popen] = []      # the commands running now (several: steps run together)
        self.stopped: Optional[int] = None
        self.timed_out = False
        self.deadline: Optional[float] = None
        self.processes = 1                              # ``--vram-processes``: how many share its graphics memory
        self.plan_link: Optional['PlanLink'] = None     # ``--item``: its link process, reaped in the loops
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, self._signal)
        signal.signal(signal.SIGALRM, self._alarm)

    def _signal(self, signum, _frame):
        """A stop: noted, passed to the command's group, and the group killed ``GRACE_SECONDS`` later if it is still
        there.  Nothing is raised from the handler (it can land inside a transaction, or between starting the
        command and recording it): the waits check ``stopped`` (``check_stop``)."""
        self.stopped = signum
        if self.children:
            self._signal_group(signum)
            signal.setitimer(signal.ITIMER_REAL, GRACE_SECONDS)

    def _alarm(self, _signum, _frame):
        self._signal_group(signal.SIGKILL)

    def _signal_group(self, signum: int):
        """Signals the process group of every command running now."""
        for child in list(self.children):
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

    def check_stop(self):
        """Raises ``Stopped`` once a stop was noted and no command runs (while joining, waiting or between steps)."""
        if self.stopped is not None and not self.children:
            raise Stopped(self.stopped)

    @property
    def name(self) -> str:
        return q.label(self.row)

    def transaction(self):
        """``jobqueue.transaction`` with the wrapper's patience: a locked database is tried again, said in the job's
        log once a minute (``jobqueue.begin``), so a stalled disk ends neither the wrapper nor its job."""
        return q.transaction(self.con, self.patience, say)

    def join(self, fields: dict) -> int:
        """Records the job as ``queued`` and holds its job lock (its liveness) from the same transaction on, which first
        makes the schema or brings it up to this code's (``jobqueue.setup``: a join alone changes it)."""
        now = time.time()
        row = {**fields, 'status': 'queued', 'queued_ts': now, 'host': os.uname().nodename, 'pid': os.getpid()}
        columns = [key for key in row if key in q._COLUMNS]     # pylint: disable=protected-access
        values = [json.dumps(row[key]) if key in q._JSON and row[key] is not None else row[key]  # pylint: disable=protected-access
                  for key in columns]
        with self.transaction():
            q.setup(self.con)
            # One worktree, one agent name; ``setup`` runs in the main checkout for another tree, under any name.
            others = [r['agent'] for r in self.con.execute(
                "SELECT DISTINCT agent FROM jobs WHERE checkout = ? AND agent != ? AND verb != 'setup'",
                (row.get('checkout'), row.get('agent')))] if row.get('checkout') and row.get('verb') != 'setup' else []
            cursor = self.con.execute(f"INSERT INTO jobs ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})",
                                      values)
            self.id = cursor.lastrowid
            self.job_fd = q.take_lock(q.lock_path(self.directory, f'job-{self.id}'))
            if self.job_fd is None:
                raise JobError(f"job {self.id}'s lock is held by another process")
        self.row = {**row, 'id': self.id}
        os.environ[JOB_ID_ENV] = str(self.id)        # the wrapper's own reports (``--progress-lines``)
        if others:
            say(f"warning: this checkout ({row['checkout']}) ran jobs as {', '.join(sorted(others))} before; an agent "
                f"uses one --agent name for all its work")
        return self.id

    def wait(self) -> float:
        """Blocks until it is the job's turn (its row ``running`` in its place, by the settings in ``config``); returns
        the seconds waited.  ``Skipped`` for an ``--after-ok`` job whose jobs did not all complete.  What it waits for
        is said at once, every ``UPDATE_SECONDS``, and when that changes (but for the load's coming and going)."""
        began = time.monotonic()
        update = said = None
        card = None
        while True:
            self.check_stop()
            with self.transaction():
                now = time.time()
                if card is not None:
                    jobline.keep_card(self.con, card)
                current = jobline.turn(self.con, self.directory, self.id, now)
                if current.place is not None:
                    q.update(self.con, self.id, status='running', place=current.place, admitted_ts=now)
                    # As the line knows it now: its priority may have been changed and its estimate refreshed since.
                    (self.row,) = q.read_jobs(self.con, 'id = ?', (self.id,))
            waited = time.monotonic() - began
            if current.place is not None:
                self.config = current.config
                return waited
            if current.skip:
                raise Skipped(current.skip)
            if current.ask and card is None:
                card = gpu.read_card()          # outside the transaction: nobody waits for nvidia-smi
                continue
            card = None
            news = (current.hold if current.hold not in ('load', 'slot', 'start') else 'slot', current.config.ignored)
            if update is None or time.monotonic() >= update or news != said:
                (self.row,) = q.read_jobs(self.con, 'id = ?', (self.id,))
                say(f"{self.name} (priority {self.row['priority']}) {current.reason(self.row)}. It starts by itself; "
                    f"next update in {q.duration(q.UPDATE_SECONDS)}.")
                update, said = time.monotonic() + q.UPDATE_SECONDS, news
            if self.plan_link is not None:
                self.plan_link.poll()
            time.sleep(q.POLL_SECONDS * (AFTER_POLLS if current.hold.startswith('after') else 1))

    def set_steps(self, steps: list[dict]):
        self.record(steps=steps)

    def record(self, **fields):
        """Sets ``fields`` on the job's row while its commands run (its steps, its command's pid).  A database still
        locked past the wrapper's patience leaves them unrecorded, said in the job's log: the row's bookkeeping never
        ends the job."""
        self.row.update(fields)
        try:
            with self.transaction():
                q.update(self.con, self.id, **fields)
        except sqlite3.OperationalError as error:
            if not q.locked(error):
                raise
            say(f"{self.name}: its {', '.join(fields)} not recorded ({error}); the job goes on")

    def run_commands(self, steps: list[Step], env: dict, ended=None) -> list[int]:
        """Runs ``steps``' commands at the same time (one step: just it), each in its own process group with the job's
        lock handed down (should the wrapper be killed, the job counts until the last of them is gone); returns their
        exit codes (128 + signal when killed, 127 for a program that isn't there).  One command's output
        passes straight through; several are each kept and shown whole, in order, once all have ended.
        ``ended(index, code)`` is called as each command ends (the job's steps then show which suite is done while
        the others still run)."""
        codes: list = [None] * len(steps)
        outputs: list = [None] * len(steps)
        running: list[tuple[int, subprocess.Popen]] = []
        try:
            for index, step in enumerate(steps):
                if callable(step.command):
                    codes[index] = step.command()
                    continue
                if len(steps) > 1:
                    outputs[index] = tempfile.TemporaryFile()      # pylint: disable=consider-using-with
                try:
                    child = subprocess.Popen(step.command, cwd=step.cwd, env={**env, **step.env},  # pylint: disable=consider-using-with
                                             stdout=outputs[index],
                                             stderr=None if outputs[index] is None else subprocess.STDOUT,
                                             preexec_fn=q.child_setup(os.getpid()), pass_fds=(self.job_fd,))
                except OSError as error:        # no such program: the step fails as a shell's would
                    say(f"{step.name}: {error}")
                    codes[index] = 127
                    continue
                self.children.append(child)
                running.append((index, child))
                if self.stopped is not None:        # a stop noted while the command was starting
                    self._signal(self.stopped, None)
            if running:
                self.record(child=running[0][1].pid)
            pending = dict(running)
            while pending:
                for index, child in list(pending.items()):
                    code = child.poll()
                    if code is None:
                        continue
                    del pending[index]
                    codes[index] = code if code >= 0 else 128 - code
                    if ended is not None:
                        ended(index, codes[index])
                if not pending:
                    break
                remaining = None if self.deadline is None else self.deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    self.timed_out = True
                    self._stop_groups()
                    self.deadline = None
                    continue
                # One command left: sleep until it ends; several: look at each a few times a second.
                pause = STEP_POLL_SECONDS if len(pending) > 1 else None
                if self.plan_link is not None and self.plan_link.poll():
                    pause = PLAN_POLL_SECONDS if pause is None else min(pause, PLAN_POLL_SECONDS)
                if remaining is not None:
                    pause = remaining if pause is None else min(pause, remaining)
                try:
                    next(iter(pending.values())).wait(timeout=pause)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            self._signal_group(signal.SIGKILL)     # nothing of the job outlives its commands
            self.children = []
            for step, output, code in zip(steps, outputs, codes):
                if output is not None:
                    say(f"--- {step.name}: exit {code} ---")
                    output.seek(0)
                    sys.stdout.flush()
                    shutil.copyfileobj(output, sys.stdout.buffer)
                    sys.stdout.flush()
                    output.close()
        return codes

    def _stop_groups(self):
        """A timeout: SIGTERM to every command's group, then SIGKILL once ``GRACE_SECONDS`` passed."""
        self._signal_group(signal.SIGTERM)
        until = time.monotonic() + GRACE_SECONDS
        for child in list(self.children):
            try:
                child.wait(timeout=max(0.0, until - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        self._signal_group(signal.SIGKILL)

    def run_steps(self, steps: list[Step], timeout: Optional[float]) -> int:
        """The job's steps in order, neighbouring ``together`` ones at the same time; returns the first failing
        step's exit code (0: all passed).  A failing ``required`` step ends the job (a build before its tests);
        after a failing one that is not (a test suite of ``test all``) the rest still run, so one entry shows every
        suite."""
        env = {key: value for key, value in os.environ.items() if key != JOB_ESTIMATE_ENV}
        env.update({JOB_ID_ENV: str(self.id), JOB_LABEL_ENV: self.row['name'], **OLD_QUEUE_OFF})
        env.pop(gpu.BUDGET_ENV, None)       # another job's, when this one is started inside it
        if self.row.get('vram'):
            env[gpu.BUDGET_ENV] = f"{self.row['vram'] / self.processes:.0f}"
        self.deadline = None if timeout is None else time.monotonic() + timeout
        progress = [{'name': step.name, 'status': 'pending'} for step in steps]
        groups: list[list[int]] = []
        for index, step in enumerate(steps):
            if step.together and groups and steps[groups[-1][-1]].together:
                groups[-1].append(index)
            else:
                groups.append([index])
        code = 0
        for group in groups:
            if self.stopped is not None:
                break
            if len(steps) > 1:
                for index in group:
                    progress[index]['status'] = 'running'
                self.set_steps(progress)
            def ended(position: int, result: int, group=group):
                progress[group[position]]['status'] = 'completed' if result == 0 else 'failed'
                self.set_steps(progress)
            results = self.run_commands([steps[index] for index in group], env, ended if len(steps) > 1 else None)
            if len(steps) > 1:
                for index, result in zip(group, results):
                    progress[index]['status'] = 'completed' if result == 0 else 'failed'
                self.set_steps(progress)
            code = code or next((result for result in results if result), 0)
            if self.timed_out or self.stopped is not None or any(
                    result != 0 and steps[index].required for index, result in zip(group, results)):
                break
        return code

    def finish(self, status: str, code: Optional[int], result: Optional[str] = None):
        """Marks the job ended and appends it to the history table (the rates, the chains' model and the calibration
        learn from it; a chain's seconds from its plan, ``jobqueue.chain_seconds``).  The job's row stays for good:
        it is the machine's record of what ran (``triforce job history``)."""
        now = time.time()
        admitted = self.row.get('admitted_ts')
        actual = None if admitted is None else now - admitted
        work = self.row.get('work') or {}
        if isinstance(work, dict) and work.get('chains'):
            found = self.con.execute("SELECT plan FROM jobs WHERE id = ?", (self.id,)).fetchone()
            try:
                plan = json.loads(Path(found['plan']).read_text(encoding='utf-8')) if found and found['plan'] else None
            except (OSError, ValueError):
                plan = None
            work = q.chain_seconds(work, actual, status, plan if isinstance(plan, dict) else None)
        with self.transaction():
            q.update(self.con, self.id, status=status, finished_ts=now, exit_code=code, result=result)
            self.con.execute("INSERT INTO history (job, kind, work, estimate, actual, status, finished_ts) "
                             "VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (self.id, self.row.get('kind'), json.dumps(work), self.row.get('estimate'), actual,
                              status, now))
            if isinstance(work, dict) and work.get('chains'):
                q.refresh_estimates(self.con)    # what its chains took moves the live chains' estimates
        if self.job_fd is not None:
            os.close(self.job_fd)
        self.job_fd = None
        try:        # the job's lock file has done its work (a late probe of it only recreates an empty file)
            q.lock_path(self.directory, f'job-{self.id}').unlink()
        except OSError:
            pass


def count_lines(path: Path, total: Optional[float], unit: str, stop) -> None:
    """``run --progress-lines``: the lines of ``path`` as the job's progress, every ``jobs.PROGRESS_SECONDS``, until
    ``stop`` is set."""
    while not stop.wait(jobs.PROGRESS_SECONDS):
        try:
            with open(path, 'rb') as file:
                done = sum(1 for _ in file)
        except OSError:
            continue
        jobs.progress(done, total, unit)


class PlanLink:
    """``run|golden --item ITEM [--answers N]``: the job linked to a run plan item by **main's** CLI (the console
    script of the checkout this code's git common directory names, ``main_checkout``; docs/run-plan.md §3), never by
    this checkout's code: ``check`` before the job queues (a wrong item refuses the job; a plan that can't be reached
    is a warning and the job queues), ``start`` after it joins (a process the wrapper never waits on for its turn,
    reaped by ``poll`` in its loops), ``finish`` before it exits: the link waited for (``PLAN_SECONDS``), then
    ``plan settle --job`` so an item its job checked off is stored."""

    def __init__(self, item: str, agent: str, answers: Optional[list] = None):
        self.item, self.agent, self.answers = item, agent, [str(number) for number in answers or []]
        self.cli = main_cli()
        self.process: Optional[subprocess.Popen] = None
        self.reported = False

    def _command(self, *args: str) -> list[str]:
        return [str(self.cli), 'plan', *args]

    def by_hand(self, job: Optional[int]) -> str:
        answers = f" --answers {' '.join(self.answers)}" if self.answers else ''
        return (f"~/git/triforce/.venv/bin/triforce plan link {self.item} --job {job if job else 'ID'} "
                f"--agent {self.agent}{answers}")

    def check(self):
        """``plan check-link``: ``JobError`` when the item is wrong (exit 2); a warning when the plan can't be
        reached (no main CLI, a timeout, plan.db unusable): the job queues anyway."""
        if self.cli is None:
            say(f"warning: --item {self.item}: main's `triforce` CLI is not there; the job queues unlinked: link it "
                f"by hand once it joins ({self.by_hand(None)})")
            return
        command = self._command('check-link', self.item, '--agent', self.agent,
                                *(['--answers', *self.answers] if self.answers else []))
        try:
            out = subprocess.run(command, capture_output=True, text=True, timeout=PLAN_SECONDS, check=False,
                                 stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as error:
            say(f"warning: --item {self.item}: the run plan can't be reached ({error}); the job queues unlinked: "
                f"{self.by_hand(None)}")
            return
        if out.returncode == 2:
            message = (out.stderr or out.stdout).strip().removeprefix('triforce plan: error: ')
            raise JobError(f"--item {self.item}: {message}")
        if out.returncode != 0:
            say(f"warning: --item {self.item}: the run plan can't be reached ({(out.stderr or out.stdout).strip()}); "
                f"the job queues unlinked: {self.by_hand(None)}")

    def start(self, job: int):
        if self.cli is None:
            return
        command = self._command('link', self.item, '--job', str(job), '--agent', self.agent,
                                *(['--answers', *self.answers] if self.answers else []))
        try:
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,  # pylint: disable=consider-using-with
                                            stdin=subprocess.DEVNULL)
        except OSError as error:
            say(f"warning: the run plan link of job #{job} could not start ({error}); {self.by_hand(job)}")

    def poll(self) -> bool:
        """Reaps the link once it ended (its result said); True while it still runs."""
        if self.process is None or self.reported:
            return False
        if self.process.poll() is None:
            return True
        self._report()
        return False

    def _report(self):
        self.reported = True
        output = (self.process.stdout.read() if self.process.stdout else '').strip()
        if self.process.returncode == 0:
            say(f"run plan: {output.splitlines()[0] if output else 'linked'}"
                + ''.join(f"\n  {line}" for line in output.splitlines()[1:]))
        else:
            say(f"warning: the run plan link failed (exit {self.process.returncode}: {output}); link it by hand: "
                f"{self.by_hand(self.job)}")

    @property
    def job(self) -> Optional[str]:
        args = self.process.args if self.process is not None else []
        return args[args.index('--job') + 1] if '--job' in args else None

    def finish(self, job: int):
        """Before the wrapper exits: the link waited for (up to ``PLAN_SECONDS``), then the plan settled."""
        if self.process is not None and not self.reported:
            try:
                self.process.wait(timeout=PLAN_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self._report()
        if self.cli is None or self.process is None or self.process.returncode != 0:
            return
        try:
            out = subprocess.run(self._command('settle', '--job', str(job), '--agent', self.agent),
                                 capture_output=True, text=True, timeout=PLAN_SECONDS, check=False,
                                 stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as error:
            out = None
            say(f"warning: the run plan was not settled ({error}): `triforce plan settle --job {job}`")
        if out is not None and out.returncode != 0:
            say(f"warning: the run plan was not settled ({(out.stderr or out.stdout).strip()}): "
                f"`triforce plan settle --job {job} --agent {self.agent}`")
        elif out is not None and out.stdout.strip() and out.stdout.strip() != 'nothing to settle':
            say(f"run plan: {out.stdout.strip()}")


def main_cli() -> Optional[Path]:
    """Main's ``triforce`` console script, found from this code's own checkout (its git common directory), never
    from the caller's folder; None when there is none."""
    try:
        main = main_checkout(Path(__file__).resolve().parent)
    except (OSError, subprocess.CalledProcessError):
        return None
    script = main / '.venv' / 'bin' / 'triforce'
    return script if script.is_file() else None


def run_job(fields: dict, steps: list[Step], timeout: Optional[float] = None,
            on_timeout: Optional[Callable[[], str]] = None, after: Optional[Callable[[], None]] = None,
            lines: Optional[tuple] = None, plan_link: Optional[PlanLink] = None, processes: int = 1) -> int:
    """Joins, waits, runs ``steps`` and finishes one job; returns the exit code.  ``on_timeout``: running out of
    time is a result (its text; exit 0); ``after``: runs inside the job once its steps ended (an archive);
    ``lines``: (file, total, unit) counted as the job's progress; ``plan_link``: ``--item``'s link, started once the
    job joined and finished before the wrapper returns; ``processes``: how many share the job's graphics memory."""
    wrapper = Wrapper()
    wrapper.processes = processes
    try:
        return _run_job(wrapper, fields, steps, timeout, on_timeout, after, lines, plan_link)
    finally:
        if plan_link is not None and wrapper.id is not None:
            plan_link.finish(wrapper.id)


def _run_job(wrapper: 'Wrapper', fields: dict, steps: list[Step], timeout: Optional[float],
             on_timeout: Optional[Callable[[], str]], after: Optional[Callable[[], None]], lines: Optional[tuple],
             plan_link: Optional[PlanLink]) -> int:
    try:
        wrapper.join(fields)
        if plan_link is not None:
            plan_link.start(wrapper.id)
            wrapper.plan_link = plan_link
        waited = wrapper.wait()
        row = wrapper.row
        est = '' if row.get('estimate') is None else f", estimated {q.duration(row['estimate'])}"
        # A ``run`` of priority 1 promised to be short, and is stopped when it isn't.
        stops = jobline.stop_after(wrapper.config, {**row, 'timeout': timeout})
        cut, timeout = stops != timeout, stops
        share = wrapper.config.share(row['priority'])
        outside = jobunit.enter(f"{row['name']}-{row['id']}", share)
        vram = '' if not row.get('vram') else f", {gpu.gigabytes(row['vram'])} of graphics memory"
        say(f"{wrapper.name} starts ({row['place']}, priority {row['priority']}{vram}{est})"
            + (f" after waiting {q.duration(waited)}" if waited >= 1 else '')
            + (f"; a run of priority 1 is stopped at {q.duration(stops)}" if cut else ''))
        if outside is not None:
            say(f"note: it runs without a processor share of its own ({outside})")
        began = time.monotonic()
        stop = threading.Event()
        if lines is not None:
            threading.Thread(target=count_lines, args=(*lines, stop), daemon=True).start()
        # A training's steps a second: sampled, judged against its normal, a notice when it turns SLOW (jobspeed).
        watch = jobspeed.Watch(wrapper.id, say, wrapper.directory)
        card = jobunit.CardWatch(wrapper.id, row.get('vram'), outside is None, say, wrapper.directory)
        for watcher in (watch, card):
            threading.Thread(target=watcher.run, args=(stop,), daemon=True).start()
        try:
            code = wrapper.run_steps(steps, timeout)
        finally:
            stop.set()
        result = None
        if wrapper.timed_out:
            status = 'timeout'
            if cut:
                result, code = f"stopped at {q.duration(stops)}, as a run of priority 1 is", 124
            elif on_timeout is not None:
                result, status, code = on_timeout(), 'completed', 0
            else:
                code = 124
        elif wrapper.stopped is not None:
            status, code = 'interrupted', code or 128 + wrapper.stopped
        elif code == gpu.OVER_BUDGET_CODE and row.get('vram'):
            status, result = q.OVER_BUDGET, gpu.asked_text(row['vram'])
        else:
            status = 'completed' if code == 0 else 'failed'
        if after is not None and not wrapper.stopped:
            after()
        wrapper.finish(status, code, result)
        say(f"{wrapper.name} {status}{f' ({result})' if result else ''} after {q.duration(time.monotonic() - began)}"
            f" (exit {code})")
        try:        # a training's last line: its mean steps a second against its normal, in or out of bounds
            speed = watch.final()
        except (OSError, sqlite3.Error):
            speed = None
        if speed:
            say(speed)
        return code
    except Stopped as stop:
        if wrapper.id is not None:
            wrapper.finish('interrupted', 128 + stop.signum)
        say(f"{wrapper.name if wrapper.id else 'the job'} stopped while it waited")
        return 128 + stop.signum
    except Skipped as skipped:
        wrapper.finish('skipped', SKIPPED_CODE, str(skipped))
        say(f"{wrapper.name} skipped ({skipped}) (exit {SKIPPED_CODE})")
        return SKIPPED_CODE


# --------------------------------------------------------------------------------------------------- verbs

def plan_link(args) -> Optional['PlanLink']:
    """``--item``'s link (checked now: a wrong item refuses the job), None without ``--item``."""
    if getattr(args, 'item', None) is None:
        if getattr(args, 'answers', None):
            raise JobError("--answers goes with --item")
        return None
    link = PlanLink(args.item, args.agent, args.answers)
    link.check()
    return link


def _item_arguments(parser: argparse.ArgumentParser):
    parser.add_argument('--item', default=None, metavar='ITEM',
                        help="the run plan item this job works on (57, a key, or VERSION:57; docs/run-plan.md): "
                             "linked by main's `triforce plan` when the job joins")
    parser.add_argument('--answers', nargs='+', type=int, default=[], metavar='JOB',
                        help="with --item: the item's failed jobs this one answers (a relaunch)")


def _common(parser: argparse.ArgumentParser, subtask: bool = True, desc: bool = True):
    parser.add_argument('--agent', required=True,
                        help="the agent's name or its worktree/branch, whichever says more; the same for all its work")
    parser.add_argument('--task', required=True, help="the major task (e.g. Retraining)")
    if subtask:
        parser.add_argument('--subtask', required=True, help="the part of the task (e.g. d3)")
    if desc:
        parser.add_argument('--desc', required=True, help=f"one sentence, at most {DESC_LIMIT} characters")
    parser.add_argument('--detach', action='store_true',
                        help="start the job outside this shell (a systemd user unit) and return once it joined the "
                             "line, its id on stdout (for --after) and its unit on stderr: it then waits its turn and "
                             "runs whatever becomes of the caller; `triforce job wait UNIT` watches it")


def _priority_argument(parser: argparse.ArgumentParser, default: int):
    parser.add_argument('--priority', type=parse_priority, default=default, metavar='N',
                        help=f"0: needed now (the lead and the owner alone); 1: short and holding somebody up; 2: "
                             f"normal; 3 and more: when there is room; the lowest starts first (default {default})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='triforce job', description=__doc__.split('\n\n', maxsplit=1)[0])
    sub = parser.add_subparsers(dest='verb', required=True)
    run = sub.add_parser('run', help="run a command in the job queue (-- COMMAND...)")
    _common(run)
    _priority_argument(run, q.NORMAL)
    run.add_argument('--vram', type=parse_memory, default=None, metavar='AMOUNT',
                     help="the graphics memory the job may take, all its processes together (6G, 900M): a training "
                          "holds itself to it; default: what the last runs of the same setup took")
    run.add_argument('--vram-processes', type=int, default=1, metavar='N',
                     help="how many processes of the job share --vram at the same time, each an equal part")
    run.add_argument('--after', type=job_ids, action='append', default=[], metavar='JOB[,JOB]',
                     help="only for a job that needs these jobs' results: it is passed in the line until they (their "
                          "ids) have ended, however they ended")
    run.add_argument('--after-ok', action='store_true',
                     help="with --after: each must have completed, else this job ends skipped without running "
                          f"(exit {SKIPPED_CODE})")
    run.add_argument('--timeout', type=parse_duration, default=None,
                     help="stop the command after this long (40m, 2h); required for a command the queue can't "
                          "measure (a script, an old version's tool), where it is the estimate too")
    run.add_argument('--progress-lines', default=None, metavar='FILE',
                     help="count FILE's lines as the job's progress (e.g. a chain's --output JSON lines)")
    run.add_argument('--total', type=float, default=None, help="with --progress-lines: the lines at the end")
    run.add_argument('--unit', default='lines', help="with --progress-lines: what a line is (default lines)")
    _item_arguments(run)
    report = sub.add_parser('progress', help="report the progress of the job this command runs in")
    report.add_argument('done', type=float)
    report.add_argument('total', type=float, nargs='?', default=None)
    report.add_argument('--unit', default='steps')
    report.add_argument('--label', default=None, help="one counter of several (default: the unit)")
    golden = sub.add_parser('golden', help="race the golden path for at most --timeout")
    _common(golden, subtask=False, desc=False)
    golden.add_argument('--subtask', default=None, help="default: the version raced (or the --models-dir team)")
    golden.add_argument('--desc', default=None)
    _priority_argument(golden, q.NORMAL)
    golden.add_argument('--timeout', type=parse_duration, required=True, help="how long the race may run: its estimate")
    golden.add_argument('--out', default=None, help="the replays' folder (default runs/golden/<yymmdd-hhmmss>)")
    golden.add_argument('--count', type=int, default=1, help="golden paths raced, each from its own seeds")
    golden.add_argument('--version', default=None,
                        help="the version the race lands (its replays archived under it; default the checkout's "
                             "VERSION: a replay's META says the version of the code that played)")
    _item_arguments(golden)
    builder = sub.add_parser('build', help="maturin develop --release in this checkout, then its stamp")
    _common(builder, subtask=False, desc=False)
    _priority_argument(builder, q.SHORT)
    builder.add_argument('--timeout', type=parse_duration, default=None)
    test = sub.add_parser('test', help="test suites in this checkout, run side by side")
    test.add_argument('suites', nargs='+', choices=(*SUITES, 'all'), metavar='SUITE',
                      help=f"one or more of {', '.join(SUITES)}; all: the four")
    _common(test, subtask=False, desc=False)
    test.add_argument('--build', action='store_true', help="build first, as one entry with both steps")
    _priority_argument(test, q.SHORT)
    test.add_argument('--timeout', type=parse_duration, default=None)
    setup = sub.add_parser('setup', help="a worktree ../triforce-<branch> with its links, venv and build")
    setup.add_argument('branch')
    setup.add_argument('--from', dest='start', default='main')
    setup.add_argument('--agent', default=None, help="default: the branch")
    _priority_argument(setup, q.SHORT)
    setup.add_argument('--frozen-lock', action='store_true',
                       help="install the start's uv.lock as it stands though it is behind its pyproject.toml (the tags "
                            "before 2.0.2.0; those from 2.0.0.16 on then lack pytest-xdist)")
    show = sub.add_parser('list', help="the queue: running, waiting and recently finished jobs")
    show.add_argument('--all', action='store_true', help="every finished job, not only the last hour's")
    show.add_argument('--calibration', action='store_true', help="estimates against actual times, per kind")
    number = sub.add_parser('priority', help="give a waiting job another number (your own; the lead and the owner any)")
    number.add_argument('job', type=int, help="the job's id (triforce job list)")
    number.add_argument('priority', type=parse_priority, metavar='N', help="0 to 65535, the lowest starts first")
    number.add_argument('--agent', required=True, help="your name, as the job was queued with")
    doctor = sub.add_parser('doctor', help="the checks every job start makes, for a checkout (exit 1 on a red flag)")
    doctor.add_argument('path', nargs='?', default='.', help="a folder of the checkout (default this one)")
    past = sub.add_parser('history', help="every job that ended: when it queued, started and ended, where it ran")
    past.add_argument('--since', type=parse_duration, default=None, metavar='DURATION',
                      help="only jobs that ended within this long (24h, 90m); default: all")
    past.add_argument('--agent', default=None, help="only this agent's jobs")
    past.add_argument('--waits', action='store_true', help="how long the jobs of each priority waited, not the jobs")
    past.add_argument('--json', action='store_true', help="the rows (or the waits) as JSON")
    wait = sub.add_parser('wait', help="wait for detached jobs (--detach) to end; safe to stop and start again")
    wait.add_argument('units', nargs='+', metavar='UNIT',
                      help="the unit names --detach said on stderr (its stdout is the job's id)")
    wait.add_argument('--timeout', type=parse_duration, default=None,
                      help="give up waiting after this long (exit 124; the jobs go on)")
    speed = sub.add_parser('speed', help="trainings' steps a second from the record: shape, start, end, steps, mean, "
                                         "normal, in or out of bounds, the jobs beside each")
    speed.add_argument('jobs', nargs='*', type=int, metavar='JOB', help="these jobs (default: --last 10)")
    speed.add_argument('--last', type=int, default=None, metavar='N', help="the N latest trainings (running too)")
    speed.add_argument('--since', type=parse_duration, default=None, metavar='DURATION',
                       help="the trainings that ran within this long (24h, 90m)")
    speed.add_argument('--series', type=int, default=None, metavar='JOB', help="one training's samples")
    speed.add_argument('--backfill', action='store_true',
                       help="fill the record of trainings that ran before it from their logs' run folders "
                            "(metrics.jsonl); again later, it adds what an older code's training ran since")
    return parser


def detach(args, head: list[str], extra: list[str]) -> int:
    """``--detach``: this same ``triforce job`` command started as a transient systemd user unit, outside the
    caller's process tree.  A job that waits its turn for hours then no longer dies with the shell or the agent that
    queued it (Nov 23: with 30 jobs in line, callers' own time limits killed waiting wrappers).  Its output goes to
    ``q.detached_dir()/<unit>.log``; ``triforce job wait UNIT`` follows it; ``systemctl --user stop UNIT`` stops it
    (one SIGTERM to the wrapper, as for any job).  What the job would refuse at once (a ``--desc`` past
    ``DESC_LIMIT``, a refused command, ``check_run``'s refusals) is refused here, before the unit starts: the caller's
    exit code and stderr say so, not only the unit's log (Rooms49, Nov 27).  The caller then waits for the job to
    join the line (up to ``DETACH_JOIN_SECONDS``) and prints its id on stdout, the one thing a pipeline queued up
    front needs (Dec 18: ``T=$(triforce job run --detach ...)``, then ``--after $T``); a unit that ends before its job
    joins (a tool's argument error) fails the caller with the end of its log (exit 2), and a job that has not joined
    in that time prints no id and exits ``DETACH_LATE_CODE``, its unit going on (a pipeline under ``set -e`` stops
    there rather than queue the rest after nothing)."""
    if args.verb == 'run':
        check_description(args.desc)
        check_command(extra)
        check_run(args)
    elif args.verb == 'golden' and args.desc is not None:
        check_description(args.desc)
    plan_link(args)
    if shutil.which('systemd-run') is None:
        raise JobError("--detach needs systemd-run (a systemd user session); run the job without it")
    label = '-'.join(str(part) for part in (args.agent, args.task, getattr(args, 'subtask', None) or args.verb)
                     if part)
    unit = f"tfjob-{re.sub(r'[^A-Za-z0-9_.]+', '-', label)[:80]}-{time.strftime('%H%M%S')}-{os.getpid()}"
    q.detached_dir().mkdir(parents=True, exist_ok=True)
    log = q.detached_dir() / f'{unit}.log'
    command = [*(arg for arg in head if arg != '--detach'), *(['--', *extra] if extra else [])]
    # Not the caller's job's: the unit runs outside it (a training queued from inside a job, a job --after the caller).
    env = [f'--setenv={key}={value}' for key, value in os.environ.items()
           if '\n' not in value and key not in (JOB_ID_ENV, JOB_LABEL_ENV, gpu.BUDGET_ENV, 'SYSTEMD_EXEC_PID',
                                                'INVOCATION_ID')]
    # ``-P``: the unit starts in the caller's folder, which must not be searched for modules (an old-version tree's
    # own ``triforce`` package there would shadow this one: "No module named triforce.job", Nov 23).
    subprocess.run(['systemd-run', '--user', '--collect', '--quiet', f'--unit={unit}',
                    f'--working-directory={Path.cwd()}', '-p', f'StandardOutput=file:{log}',
                    '-p', f'StandardError=file:{log}', *env, sys.executable, '-P', '-m', 'triforce.job', *command],
                   check=True)
    job_id, deadline = None, time.monotonic() + DETACH_JOIN_SECONDS
    while job_id is None and time.monotonic() < deadline:
        job_id = q.unit_job(unit)
        if job_id is None and not unit_active(unit):
            job_id = q.unit_job(unit)       # it may have joined and ended between the two looks
            break
        if job_id is None:
            time.sleep(DETACH_POLL_SECONDS)
    if job_id is not None:
        print(job_id, flush=True)
        say(f"detached as {unit}; job #{job_id}; output in {log}; follow it with: triforce job wait {unit}")
        return 0
    if not unit_active(unit):
        try:
            tail = log.read_text(encoding='utf-8', errors='replace').splitlines()[-WAIT_TAIL_LINES:]
        except OSError:
            tail = []
        say(f"{unit} ended before its job joined the line; the end of its output ({log}):")
        print('\n'.join(tail), file=sys.stderr, flush=True)
        return 2
    say(f"detached as {unit}; its job has not joined the line within {q.duration(DETACH_JOIN_SECONDS)} (no id "
        f"printed; the unit goes on and its id is in {log} once it joins); follow it with: triforce job wait {unit}")
    return DETACH_LATE_CODE


def unit_active(unit: str) -> bool:
    state = subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True, check=False)
    return state.stdout.strip() in ('active', 'activating')


def wait_report(con, job_id: int, now: float) -> list[str]:
    """What ``triforce job wait`` says of a running job every ``WAIT_REPORT_SECONDS``: its progress and, for a
    training, its steps a second against its normal (``jobspeed.speed_line``) and the SLOW line when it is
    (``jobspeed.slow_line``).  Its ``HEALTH:`` line is said apart, when it changes (``health_news``)."""
    found = q.read_jobs(con, 'id = ?', (job_id,))
    if not found or found[0]['status'] != 'running':
        return []
    job = found[0]
    lines = [f"{q.label(job)} {q.tags(job, now)}", *(f"  {line}" for line in q.progress_lines(job, now))]
    speed = jobspeed.speed_line(job)
    if speed:
        lines.append(f"  {speed}")
    slow = jobspeed.slow_line(con, job)
    if slow:
        lines.append(f"  {slow}")
    return lines


def health_line(job: dict) -> Optional[str]:
    """A training's (or a probe's) ``HEALTH:`` line at its last checkpoint (``jobs.report_health``, ``lab.watch``),
    None before its first."""
    report = job.get('health')
    return report.get('line') if isinstance(report, dict) else None


def health_news(units: list, seen: dict) -> list[str]:
    """``triforce job wait``'s look at every poll: the ``HEALTH:`` line of each of ``units``' jobs whose health
    changed since ``seen`` (unit -> the last record said), so the waiting agent hears a flag at once."""
    news = []
    try:
        con = q.connect()
        try:
            for unit in units:
                job_id = q.unit_job(unit)
                found = [] if job_id is None else q.read_jobs(con, 'id = ?', (job_id,))
                report = found[0].get('health') if found else None
                if isinstance(report, dict) and report != seen.get(unit):
                    seen[unit] = report
                    news.append(f"#{job_id} {report.get('line')}")
        finally:
            con.close()
    except (OSError, sqlite3.Error):
        pass
    return news


def cmd_wait(args) -> int:
    """``triforce job wait UNIT...``: blocks until the detached jobs ended, shows the end of each one's output and
    exits with the worst of their exit codes (1 for a job that ended without its closing line: killed).  Every
    ``WAIT_REPORT_SECONDS`` it says each running job's progress, a training's steps a second against its normal and
    SLOW when it is; a training's last line is its verdict (``jobspeed.final_line``: IN or OUT OF BOUNDS).  A
    training's ``HEALTH:`` line (``lab.watch``, at each checkpoint it saves) is said at the first look and whenever it
    changes (``health_news``, every ``WAIT_POLL_SECONDS``).  Stopping this command stops nothing: the jobs go on, and
    it can be run again."""
    deadline = None if args.timeout is None else time.monotonic() + args.timeout
    pending, worst = list(args.units), 0
    reported = None
    seen: dict = {}
    while pending:
        if reported is None or time.monotonic() - reported >= WAIT_REPORT_SECONDS:
            reported = time.monotonic()
            try:
                con = q.connect()
                try:
                    for unit in pending:
                        job_id = q.unit_job(unit)
                        for line in [] if job_id is None else wait_report(con, job_id, time.time()):
                            say(line)
                finally:
                    con.close()
            except (OSError, sqlite3.Error):
                pass
        for news in health_news(pending, seen):
            say(news)
        for unit in list(pending):
            if unit_active(unit):
                continue
            pending.remove(unit)
            log = q.detached_dir() / f'{unit}.log'
            if not log.is_file():
                say(f"{unit}: no such detached job (no {log})")
                worst = max(worst, 2)
                continue
            lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
            print('\n'.join(lines[-WAIT_TAIL_LINES:]))
            closing = next((re.search(r'\(exit (\d+)\)\s*$', line) for line in reversed(lines)
                            if line.startswith('triforce job:') and '(exit ' in line), None)
            if closing is None:
                say(f"{unit} ended without its closing line (killed?); its output: {log}")
            worst = max(worst, 1 if closing is None else int(closing.group(1)))
            verdict = final_speed(q.unit_job(unit))
            if verdict:
                say(verdict)
        if pending:
            if deadline is not None and time.monotonic() >= deadline:
                say(f"still going: {', '.join(pending)}")
                return 124
            time.sleep(WAIT_POLL_SECONDS)
    return worst


def final_speed(job_id: Optional[int]) -> Optional[str]:
    """A training's verdict from the record (``jobspeed.final_line``), None for another job or an unreadable db."""
    if job_id is None:
        return None
    try:
        con = q.connect()
        try:
            found = q.read_jobs(con, 'id = ?', (job_id,))
            return jobspeed.final_line(con, found[0]) if found else None
        finally:
            con.close()
    except (OSError, sqlite3.Error):
        return None


# What a legacy worktree reads through the links ``setup`` made (``docs/data-layout.md``).
LEGACY_DATA = ('roms/zelda.nes', 'trajectories', 'triforce/states/harvested')
FLAG_FILES = 8                      # the edited files a ``main-edited`` flag names before "and N more"


def in_store(name: str) -> bool:
    """Whether the shared store provides what ``LEGACY_DATA``'s ``name`` was linked for (its ROM, the current
    trajectories and harvested snapshots): a worktree made with the store has no links (``cmd_setup``)."""
    from . import paths  # pylint: disable=import-outside-toplevel
    if not paths.store_exists():
        return False
    if name == 'roms/zelda.nes':
        return (paths.shared_root() / paths.STORE_ROM).is_file()
    return paths.current_name('trajectories' if name == 'trajectories' else 'harvested') is not None


def _git_lines(root: Path, *args) -> list[str]:
    try:
        out = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return []
    return [line for line in out.stdout.splitlines() if line.strip()]


def checkout_flags(root: Path, module: bool = True) -> list[dict]:
    """The flags a job started in the checkout at ``root`` carries (round 40; ``jobs.flag``'s shape): the main
    checkout's tracked files differing from HEAD beyond ``uv.lock`` (red ``main-edited``, naming them: agents must
    never edit main); then, for a checkout whose tools are this code's (an old version's tree runs its own code in its
    own layout), a worktree behind main (note ``behind-main``), a legacy worktree's data link missing (red
    ``data-missing``), a venv whose torch, numpy or CUDA libraries are not ``uv.lock``'s (note ``libraries``,
    ``triforce.libraries``: its numbers differ in their last bits from a checkout's on the lock), and with ``module`` a
    built module that is not the build of its sources (red ``module-stale``, ``triforce.build``; the video's module,
    which no play or training loads: note ``video-stale``)."""
    flags = []
    try:
        main = main_checkout(root)
    except (OSError, subprocess.SubprocessError):
        return [{'level': 'note', 'code': 'not-a-checkout',
                 'text': f"git cannot read {root}: neither it nor the main checkout was looked at"}]
    edited = [line[3:] for line in _git_lines(main, 'status', '--porcelain', '--untracked-files=no')
              if line[3:] != 'uv.lock']
    if edited:
        more = f" and {len(edited) - FLAG_FILES} more" if len(edited) > FLAG_FILES else ''
        flags.append({'level': 'red', 'code': 'main-edited',
                      'text': f"the main checkout's tracked files differ from HEAD beyond uv.lock: "
                              f"{', '.join(edited[:FLAG_FILES])}{more}"})
    if not announces(root):
        return flags
    if root.resolve() != main.resolve():
        behind = _git_lines(root, 'rev-list', '--count', 'HEAD..main')
        if behind and behind[0] != '0':
            flags.append({'level': 'note', 'code': 'behind-main',
                          'text': f"{root.name} is {behind[0]} commits behind main"})
        missing = [name for name in LEGACY_DATA if not (root / name).exists() and not in_store(name)]
        if missing:
            flags.append({'level': 'red', 'code': 'data-missing',
                          'text': f"{root.name} lacks {', '.join(missing)}: the main checkout's data it reads "
                                  f"through the links triforce job setup makes"})
    try:
        others = libraries.computing(libraries.differences(root) or {})
    except ValueError as error:
        flags.append({'level': 'note', 'code': 'libraries', 'text': f"{root.name}'s uv.lock can't be read ({error})"})
    else:
        if others:
            flags.append({'level': 'note', 'code': 'libraries',
                          'text': f"{root.name}'s venv is not uv.lock's: {libraries.described(others)}; once nothing "
                                  f"runs from it: {' '.join(libraries.sync_command())}"})
    # A tree from before build stamps (no triforce/build.py) cannot have one: its module is not looked at.
    stamped = module and (root / 'triforce' / 'build.py').is_file()
    problem = build.problem(root) if stamped else None
    if problem:
        flags.append({'level': 'red', 'code': 'module-stale', 'text': f"{root.name}: {problem}"})
    problem = build.problem(root, build.VIDEO) if stamped and build.builds(root, build.VIDEO) else None
    if problem:
        flags.append({'level': 'note', 'code': 'video-stale', 'text': f"{root.name}: {problem}"})
    return flags


def _fields(args, verb: str, kind: str, command: list, cwd: Path, subtask: Optional[str], description: str,
            **extra) -> dict:
    """A job's row as it joins the line, with its checkout's flags (``checkout_flags``: a build or a suite builds or
    tests the module, so its stamp is not looked at), each also said."""
    facts = q.git_facts(cwd)
    root = git_root(Path(cwd).resolve())
    flags = [] if root is None else checkout_flags(root, module=verb not in ('build', 'test', 'setup'))
    for entry in flags:
        say(f"{'RED FLAG' if entry['level'] == 'red' else 'note'} {entry['code']}: {entry['text']}")
    return {'agent': args.agent, 'task': args.task, 'subtask': subtask, 'description': description, 'verb': verb,
            'priority': args.priority, 'kind': kind, 'name': q.job_label(args.agent, args.task, subtask),
            'command': command,
            'cwd': str(cwd), **facts, 'flags': flags, **extra}


def cmd_doctor(args) -> int:
    """``triforce job doctor [PATH]``: the checks every job start makes (``checkout_flags``, the module's stamp
    included) for the checkout at PATH (default this one), each one's answer printed, then its libraries against its
    lock (``library_lines``) and where the ROM and the networks (``team_lines``) and each data kind (``data_lines``)
    resolve for it; exit 1 when one is red."""
    root = git_root(Path(args.path).resolve())
    if root is None:
        raise JobError(f"{args.path} is in no git checkout")
    flags = checkout_flags(root)
    print(f"{root}: {'clean' if not flags else f'{len(flags)} flag(s)'}")
    for entry in flags:
        print(f"  {'RED FLAG' if entry['level'] == 'red' else 'note'} {entry['code']}: {entry['text']}")
    for line in library_lines(root) + team_lines(root) + data_lines(root):
        print(f"  {line}")
    return 1 if any(entry['level'] == 'red' for entry in flags) else 0


def library_lines(root: Path) -> list[str]:
    """The checkout's libraries against its ``uv.lock``: the same, or every one that differs (the flag names only those
    that compute)."""
    try:
        different = libraries.differences(root)
    except ValueError as error:
        return [f"libraries: {root / libraries.LOCK} can't be read ({error})"]
    if different is None:
        return ["libraries: no .venv or no uv.lock here to compare"]
    if not different:
        return ["libraries: uv.lock's"]
    return [f"libraries: {len(different)} not uv.lock's: {libraries.described(different)}"]


def team_lines(root: Path) -> list[str]:
    """Where the ROM (``paths.rom_candidates``' rule) and the networks a tool plays without ``--models-dir`` or
    ``--team`` (``registry.models_root``'s rule: ``$TRIFORCE_TEAM``, ``$TRIFORCE_MODELS_DIR``, the checkout's
    ``models/``, the store's current team) resolve for the checkout ``root``."""
    from . import paths  # pylint: disable=import-outside-toplevel
    explicit = os.environ.get(paths.ROM_ENV, '').strip()
    roms = [Path(explicit)] if explicit else [paths.shared_root() / paths.STORE_ROM, root / paths.CHECKOUT_ROM]
    rom = next((path for path in roms if path.is_file()), None)
    lines = [f"rom: {rom}" if rom else f"rom: missing: looked in {', '.join(map(str, roms))}"]
    team, models = os.environ.get(TEAM_ENV, '').strip(), os.environ.get(MODELS_DIR_ENV, '').strip()
    current = paths.current_team() if paths.store_exists() else None
    if team:
        lines.append(f"models: store team {team} (${TEAM_ENV})")
    elif models:
        lines.append(f"models: ${MODELS_DIR_ENV} {models} (the layout before the store)")
    elif (root / 'models').exists():
        lines.append(f"models: this checkout's folder {root / 'models'} (the layout before the store)")
    elif current:
        lines.append(f"models: store team {current} (current: {paths.teams_dir() / paths.CURRENT})")
    else:
        lines.append(f"models: missing: no {root / 'models'} and no current team in the store at "
                     f"{paths.shared_root()}")
    return lines


def data_lines(root: Path) -> list[str]:
    """Where each data kind resolves for the checkout ``root`` (``paths.data_dir``): ``this checkout's folder``,
    ``store snapshot NAME`` (pinned by the checkout's ``triforce/data_pins.yaml``, or current), or ``missing`` with
    both places looked in."""
    from . import paths  # pylint: disable=import-outside-toplevel
    pinned = paths.pins(root)
    lines = []
    for kind, relative in paths.CHECKOUT_DATA.items():
        legacy = root / relative
        folder = paths.data_dir(kind, legacy, root)
        if folder == legacy and legacy.exists():
            lines.append(f"{kind}: this checkout's folder {legacy} (the layout before the store)"
                         + (f"; the pin {pinned[kind]} is not read while it exists" if kind in pinned else ""))
        elif folder != legacy:
            why = f"pinned by {root / paths.PINS_FILE}" if kind in pinned else 'current'
            lines.append(f"{kind}: store snapshot {folder.name} ({why}: {folder})")
        else:
            lines.append(f"{kind}: missing: {paths.data_missing(kind, legacy, root)}")
    return lines


def _estimate(work: dict) -> float:
    """``work``'s estimate from the history as it is now (``jobqueue.estimate_now``)."""
    con = q.connect()
    try:
        return q.estimate_now(con, work)
    finally:
        con.close()


def settings() -> jobline.Config:
    """The settings in force, as the line goes by them (``jobline.load_config``)."""
    con = q.connect()
    try:
        with q.transaction(con, q.LOCKED_SECONDS, say):
            return jobline.load_config(q.queue_dir(), con)
    finally:
        con.close()


def check_priority(args, seconds: Optional[float]):
    """``jobline.check_priority`` for a job expected to take ``seconds`` (None: nobody knows), stopped at its
    ``--timeout``."""
    known = [value for value in (seconds, getattr(args, 'timeout', None)) if value is not None]
    try:
        jobline.check_priority(settings(), args.priority, args.agent, args.verb, min(known, default=jobline.FOREVER))
    except jobline.PriorityError as error:
        raise JobError(str(error)) from error


MEASURE = """\
the queue doesn't know how much graphics memory this training takes: no run of its setup on this code is on record.
Measure it in a minute or two, with the same command and room to spare:
    triforce job run --priority 1 --timeout 4m --vram 14G ... -- COMMAND
It is stopped after its first iterations and its peak goes on record. Then queue the same command without --vram (a run
of the lab goes on from there with --resume NAME/RUN). Or say with --vram what it may take: too little ends the run."""


def card_need(args, card: Optional[dict], training: bool) -> tuple[Optional[float], Optional[str]]:
    """(the graphics memory the job may take in megabytes, None for a job that uses no card; the setup its record
    answers for): ``--vram``, else what the last runs of the setup took (``jobqueue.recorded_need``), else what its tool
    is taken to need at first (``gpu.setup``).  Refused: a training that has none of them, and more than all jobs
    together may take.  ``card``: the tool's setup, None for one that said it uses no card."""
    key = None if card is None else card['key']
    need, said, total = args.vram, None, settings().memory
    if need is None and card is not None:
        con = q.connect()
        try:
            record, short = q.recorded_need(con, key, total), q.unsettled(con, key)
        finally:
            con.close()
        if record is not None:
            need = record[0] or None
            said = f"as the last runs of this setup took ({', '.join(f'#{job}' for job in record[1])})"
        elif card.get('first') is not None:
            need, said = card['first'], "until a run of this setup is on record"
        elif training:
            raise JobError(MEASURE + ('' if short is None else
                                      f"\n#{short[0]} trained {short[1]} iterations of it, {q.SETTLED_ITERATIONS} are "
                                      f"needed: give it a longer --timeout."))
    if need is not None and said is not None:
        say(f"graphics memory: {gpu.gigabytes(need)}, {said}")
    if need is not None and need > total:
        raise JobError(f"{gpu.gigabytes(need)} of graphics memory: all jobs together have {gpu.gigabytes(total)}, so "
                       f"it could never start")
    return need, key


def _typical(name: str) -> Optional[float]:
    con = q.connect()
    try:
        return q.typical_seconds(con, name)
    finally:
        con.close()


def check_run(args) -> list[int]:
    """What ``run`` refuses before anything starts (``--detach`` before its unit): a priority the caller may not use,
    ``--vram-processes`` without ``--vram`` or under 1; ``--after-ok`` without
    ``--after``; an ``--after`` id the queue has no job of; inside a job, a ``--after`` on that job, itself or through
    the ``--after`` of the jobs it names (it would wait for its own end).  Returns the ``--after`` ids."""
    if args.priority == q.URGENT or args.timeout is not None:
        check_priority(args, args.timeout)
    if args.vram_processes < 1 or (args.vram_processes > 1 and args.vram is None):
        raise JobError("--vram-processes N goes with --vram, and N is 1 or more")
    after = sorted({job_id for ids in args.after for job_id in ids})
    if args.after_ok and not after:
        raise JobError("--after-ok goes with --after")
    if not after:
        return after
    parent = jobs.job_id()
    inside = bool(parent) and not getattr(args, 'detach', False)
    con = q.connect()
    try:
        rows = q.read_jobs(con, f"id IN ({', '.join('?' * len(after))})", tuple(after))
        missing = [job_id for job_id in after if job_id not in {row['id'] for row in rows}]
        if missing:
            raise JobError(f"--after: the queue has no job {', '.join(f'#{job_id}' for job_id in missing)} "
                           f"(`triforce job list --all` shows them)")
        reached = set(after)            # the named jobs and every job they wait for through their own --after
        while inside and rows and parent not in reached:
            further = sorted({job_id for row in rows for job_id in row.get('after') or [] if job_id not in reached})
            reached.update(further)
            rows = q.read_jobs(con, f"id IN ({', '.join('?' * len(further))})", tuple(further)) if further else []
    finally:
        con.close()
    if inside and parent in reached:
        named = f"--after {parent}" if parent in after else f"--after {','.join(map(str, after))}"
        raise JobError(f"{named}: this command runs inside job #{parent}, which would wait for this job while it "
                       f"waits for #{parent} to end" + ('' if parent in after else " (through their own --after)"))
    return after


# A command that names a training's entry point trains, whatever runs it (``bash -c '... -m triforce.lab.train ...'``):
# its graphics memory must be known like any other training's.
TRAINING_COMMAND = re.compile(r'(?<![\w.])triforce\.(?:lab\.)?train(?![\w.])|(?<![\w.])train_round\.py(?!\w)'
                              r'|(?<![\w.-])(?:triforce|tf)(?:\s+--models-dir[= ]\S+)?\s+train(?![\w-])')


def trains(command: list[str]) -> bool:
    """Whether ``command`` names a training's entry point (``TRAINING_COMMAND``)."""
    return bool(TRAINING_COMMAND.search(' '.join(command)))


def cmd_run(args, command: list[str]) -> int:
    description = check_description(args.desc)
    check_command(command)
    after = check_run(args)
    cwd = Path.cwd()
    found = tool_of(command, cwd)
    kind, work, estimate = 'script', None, args.timeout
    card = gpu.command_setup(command, q.git_facts(cwd)['commit_id'])
    if found is not None:
        answer = ask_work(command, cwd)
        if isinstance(answer, int):
            return answer
        kind, work = answer['kind'], answer['work'] or None
        if 'card' in answer and kind != 'script':       # a tool of an older checkout doesn't say
            card = answer['card']
        if work is not None:
            estimate = round(_estimate(work), 1)
    if work is None and args.timeout is None:
        raise JobError("the queue can't measure this command (a script, a tool's subcommand without a work amount, "
                       "an old version's tool): give --timeout, its duration (e.g. --timeout 40m)")
    training = kind == q.TRAINING_KIND or trains(command)
    check_priority(args, estimate)
    parent = jobs.job_id()
    if parent and training:
        raise JobError(f"a training inside job #{parent} would wait for the slot and the graphics memory its own job "
                       f"holds: run it as the job's own command, or queue it with --detach")
    vram, key = card_need(args, card, training)
    fields = _fields(args, 'run', q.TRAINING_KIND if training else kind, command, cwd, args.subtask, description,
                     work=work, estimate=estimate, timeout=args.timeout, vram=vram, vram_key=key,
                     after=after or None, after_ok=int(args.after_ok) if after else None)
    lines = None if args.progress_lines is None else (cwd / args.progress_lines, args.total, args.unit)
    link = plan_link(args)
    return run_job(fields, [Step('run', command, cwd)], args.timeout, lines=lines, plan_link=link,
                   processes=args.vram_processes)


def cmd_progress(args) -> int:
    """``triforce job progress DONE [TOTAL]``: from a command running in a job (its environment names the job)."""
    if jobs.job_id() is None:
        raise JobError(f"progress is reported from inside a job (${JOB_ID_ENV} is not set)")
    jobs.progress(args.done, args.total, args.unit, args.label, force=True)
    return 0


def checkout_python(root: Path) -> str:
    python = root / '.venv' / 'bin' / 'python'
    return str(python) if python.exists() else sys.executable


def announces(checkout: Path) -> bool:
    """The checkout's tools answer the wrapper's dry call (``jobs.announce``); an older version's would run."""
    try:
        return JOB_ESTIMATE_ENV in (checkout / 'triforce' / 'jobs.py').read_text(encoding='utf-8')
    except OSError:
        return False


def cmd_golden(args, extra: list[str]) -> int:
    check_command(extra, options=True)
    root = git_root(Path.cwd().resolve())
    if root is None:
        raise JobError("golden runs in a checkout (no git root above this folder)")
    if not announces(root):
        raise JobError(f"{root.name}'s golden racer is an older version's (it would not answer the queue's dry call "
                       f"and may lack these flags): run it as `triforce job run --timeout 10m ... -- "
                       f".venv/bin/python zelda-headless.py OUT 1 --golden ...` with the flags that version has")
    models = next((extra[i + 1] for i, token in enumerate(extra[:-1]) if token == '--models-dir'),
                  next((token.split('=', 1)[1] for token in extra if token.startswith('--models-dir=')), None))
    try:
        version = args.version or (root / 'VERSION').read_text(encoding='utf-8').strip()
    except OSError:
        version = 'unknown'
    subtask = args.subtask or (Path(models).name if models else version)
    minutes = args.timeout / 60
    description = check_description(args.desc or fit_description(f"Golden race of {subtask} for at most {minutes:g} "
                                                                 f"minutes."))
    out = Path(args.out or root / 'runs' / 'golden' / time.strftime('%y%m%d-%H%M%S'))
    python = checkout_python(root)
    command = [python, str(root / 'zelda-headless.py'), str(out), str(args.count), *GOLDEN_FLAGS, *extra]
    answer = ask_work(command, root)
    if isinstance(answer, int):
        return answer
    check_priority(args, args.timeout)
    args.vram = None
    vram, key = card_need(args, answer.get('card'), False)
    fields = _fields(args, 'golden', 'golden', command, root, subtask, description, work=None, estimate=args.timeout,
                     timeout=args.timeout, vram=vram, vram_key=key)

    archiver = root / 'scripts' / 'archive_replays.py'
    # An older checkout's archiver has no --version (it names by META, as before); this one's files the race as the
    # version raced: --version, else the checkout's VERSION.
    named = version != 'unknown' and archiver.is_file() and "'--version'" in archiver.read_text(encoding='utf-8')

    def archive():
        if out.is_dir() and any(out.glob('*.tfreplay')):
            subprocess.run([python, str(archiver), str(out), *(['--version', version] if named else [])], cwd=root,
                           check=False)
    link = plan_link(args)
    return run_job(fields, [Step('golden', command, root)], args.timeout,
                   on_timeout=lambda: f"no golden path in {minutes:g} minutes", after=archive, plan_link=link)


def build_steps(root: Path, extra: list[str], video: Optional[bool] = None, tf: Optional[bool] = None) -> list[Step]:
    """``maturin develop --release`` in ``root``, then the module's stamp (``triforce.build``: the sources it was
    built from, which the tools check before they start); then the same for the video's module ``trivideo`` in
    ``video/py`` (zelda-map's room pictures and ``video/``'s tools) when ``video`` (default: when ``root`` has it; an
    older tree builds only the first); then the ``tf`` tool (``TF_BUILD``: release, with the Zelda core, as the
    disassembly's C proof runs it) when ``tf`` (default: when ``root`` has ``crates/tools``).  ``extra`` goes to the
    first build only."""
    maturin = str(root / '.venv' / 'bin' / 'maturin')
    env = {'CARGO_BUILD_JOBS': str(CARGO_JOBS), 'VIRTUAL_ENV': str(root / '.venv')}
    steps = [Step('build', [maturin, 'develop', '--release', *extra], root, env),
             Step('stamp', lambda: build.write_stamp(root), root)]
    if video is None:
        video = build.builds(root, build.VIDEO)
    if video:
        steps += [Step('build video', [maturin, 'develop', '--release'], root / build.VIDEO.project, env),
                  Step('stamp video', lambda: build.write_stamp(root, build.VIDEO), root)]
    if tf is None:
        tf = (root / 'crates' / 'tools' / 'Cargo.toml').is_file()
    if tf:
        steps.append(Step('build tf', list(TF_BUILD), root, {'CARGO_BUILD_JOBS': str(CARGO_JOBS)}))
    return steps


def test_steps(root: Path, suites: list[str], extra: list[str]) -> list[Step]:
    """The steps of ``suites`` (``SUITES``, in that order whatever order they were given in): ``python`` (pytest of
    ``tests`` in ``PYTEST_WORKERS`` processes; ``-- -n 0`` runs it in one), ``asm`` (the disassembly's own tests),
    ``check`` (``asm.py check``: no edit changed the code, every ``asm:`` citation resolves), ``rust`` (the cargo
    workspace's test programs side by side, ``triforce.cargo_tests``, which reports ``Rust tests`` done of the
    listed total).  Every pytest run and the Rust suite write a timing log into the logs folder
    (``triforce.testlog``; ``triforce test-times`` reads them).  They run at the same time (``together``) and none
    is ``required``: each runs whatever another did.  The suites play the store's current team: its name, read once
    when the job is made (``$TRIFORCE_TEAM``; the python suite's ``tests/conftest.py`` gives its tests a read-only view
    of it as ``$TRIFORCE_MODELS_DIR``), never a checkout's ``models/`` (round 40: a worktree's partial one gave the
    tests a partial team; the reconciliation: the main checkout's folder is moved aside).  A ``$TRIFORCE_TEAM`` or
    ``$TRIFORCE_MODELS_DIR`` already set is kept."""
    from . import paths  # pylint: disable=import-outside-toplevel
    python = checkout_python(root)
    env = {'CARGO_BUILD_JOBS': str(CARGO_JOBS)}
    if not os.environ.get(TEAM_ENV) and not os.environ.get(MODELS_DIR_ENV):
        team = paths.current_team() if paths.store_exists() else None
        if team is None:
            raise JobError(f"the test suites play the store's current team and there is none: "
                           f"{paths.teams_dir() / paths.CURRENT} is missing (set {TEAM_ENV} to a team to play)")
        env[TEAM_ENV] = team
    # The runner runs every test program whatever another did (cargo alone stops at the first failing one, Nov 23:
    # one failing program hid the state of thirty others for a 25-minute run).
    cargo = [*CARGO_TEST, *extra]
    commands = {
        'python': ('test python', [python, '-m', 'pytest', '-q', '-n', str(PYTEST_WORKERS), '--dist', 'worksteal',
                                   'tests', *extra]),
        'asm': ('test asm', [python, '-m', 'pytest', '-q', 'zelda-asm/tools', *extra]),
        'check': ('asm check', [python, 'zelda-asm/tools/asm.py', 'check', *extra]),
        'rust': ('test rust', [python, '-m', 'triforce.cargo_tests', '--', *cargo]),
    }
    return [Step(*commands[name], root, env, required=False, together=True) for name in SUITES if name in suites]


def _tools_root() -> Path:
    root = git_root(Path.cwd().resolve())
    if root is None:
        raise JobError("build and test run in a checkout (no git root above this folder)")
    return root


def cmd_build(args, extra: list[str]) -> int:
    check_command(extra, options=True)
    root = _tools_root()
    steps = build_steps(root, extra)
    check_priority(args, None)
    fields = _fields(args, 'build', 'build', steps[0].command, root, None, f"Build of {root.name}.",
                     timeout=args.timeout, estimate=_typical('build'))
    return run_job(fields, steps, args.timeout)


def cmd_test(args, extra: list[str]) -> int:
    check_command(extra, options=True)
    suites = [name for name in SUITES if name in args.suites or 'all' in args.suites]
    if extra and len(suites) > 1:
        raise JobError(f"options after -- go to one suite: name one (these are {len(suites)}: {' '.join(suites)})")
    root = _tools_root()
    steps = (build_steps(root, []) if args.build else []) + test_steps(root, suites, extra)
    named = 'all' if suites == list(SUITES) else '+'.join(suites)
    subtask = f"{named}{'+build' if args.build else ''}"
    check_priority(args, None)
    args.vram = None
    vram, key = card_need(args, {'key': 'suite python', 'first': SUITE_MB} if 'python' in suites else None, False)
    fields = _fields(args, 'test', 'test', [part for step in steps if not callable(step.command)
                                            for part in (step.command + [';'])][:-1],
                     root, subtask, f"{'Build, then the ' if args.build else 'The '}"
                     f"{', '.join(suites)} tests of {root.name}.", timeout=args.timeout,
                     estimate=_typical(f'test {subtask}'), vram=vram, vram_key=key)
    return run_job(fields, steps, args.timeout)


def main_checkout(cwd: Path) -> Path:
    common = subprocess.run(['git', '-C', str(cwd), 'rev-parse', '--path-format=absolute', '--git-common-dir'],
                            capture_output=True, text=True, check=True).stdout.strip()
    return Path(common).parent


def cmd_setup(args) -> int:
    main = main_checkout(Path.cwd())
    target = main.parent / f'triforce-{args.branch}'
    if target.exists():
        raise JobError(f"{target} exists")
    args.agent = args.agent or args.branch
    args.task = 'setup'
    check_priority(args, None)

    def link() -> int:
        # With the shared store (``triforce.paths.store_exists``) a worktree gets no links and no models folder: its
        # tools read the ROM, the data snapshots and the teams from the store (``docs/data-layout.md``).  Until the
        # lead makes it (the staged cutover), a worktree links what it always did: ``roms``, ``trajectories`` and
        # the harvested start states (never ``models``: it read the main checkout's team with ``--models-dir``; the
        # suites play the store's current team, ``test_steps``).
        from .paths import store_exists  # pylint: disable=import-outside-toplevel
        if store_exists():
            return 0
        for name in ('roms', 'trajectories', 'triforce/states/harvested'):
            if not (target / name).exists() and (main / name).exists():
                (target / name).symlink_to(main / name)
        return 0
    if not args.frozen_lock:
        problem = libraries.lock_problem(main, args.start)
        if problem:
            raise JobError(f"{problem}: a worktree gets exactly the lock's libraries. Run `uv lock` there and commit "
                           f"it, or for an old version give --frozen-lock (its lock as it stands)")
    venv_python = str(target / '.venv' / 'bin' / 'python')
    # The worktree isn't there yet: whether it builds the video's module and tf is read from the start's tree.
    def has(path: str) -> bool:
        return subprocess.run(['git', '-C', str(main), 'cat-file', '-e', f'{args.start}:{path}'],
                              capture_output=True, check=False).returncode == 0
    steps = [Step('worktree', ['git', '-C', str(main), 'worktree', 'add', str(target), '-b', args.branch, args.start],
                  main),
             Step('links', link, main),
             Step('venv', ['uv', 'venv', '--python', '3.12', str(target / '.venv')], main),
             # The build requirement on its own: the lock doesn't name it, and the builds below need it.
             Step('build requirement', ['uv', 'pip', 'install', '--python', venv_python, BUILD_REQUIREMENT], target),
             Step('install', libraries.sync_command(args.frozen_lock), target),
             *build_steps(target, [], has(f'{build.VIDEO.project}/pyproject.toml'), has('crates/tools/Cargo.toml'))]
    fields = _fields(args, 'setup', 'setup',
                     ['triforce', 'job', 'setup', args.branch, '--from', args.start,
                      *(['--frozen-lock'] if args.frozen_lock else [])], main, args.branch,
                     f"Worktree {target.name} from {args.start}: links, venv and build.", estimate=_typical('setup'))
    code = run_job(fields, steps)
    if code == 0:
        print(f"{target} is ready: cd {target}")
    return code


def cmd_list(args) -> int:
    con = q.connect()
    try:
        if args.calibration:
            history = q.read_history(con)
            rows = q.calibration(history)
            print(f"{'kind':10s} {'jobs':>5s} {'median actual/estimate':>24s} {'worst':>8s}")
            for row in rows:
                print(f"{row['kind']:10s} {row['jobs']:5d} {row['median']:24.2f} {row['worst']:8.2f}")
            rates = q.rates(history)
            print('rates: ' + ', '.join(f"{unit} {rate:.3g} s (default {q.DEFAULT_RATES[unit]:.3g})"
                                        for unit, rate in rates.items()))
            return 0
        jobline.refresh_card(con, say)
        with q.transaction(con, q.LOCKED_SECONDS, say):
            now = time.time()       # once the lock is ours: a wait for a locked database leaves no stale time
            q.sweep(con, q.queue_dir(), now)
            since = 0.0 if args.all else now - q.RECENT_SECONDS
            jobs = q.read_jobs(con, "status IN ('queued', 'running') OR finished_ts >= ?", (since,))
            state = jobline.survey(con, q.queue_dir(), now, jobs)
        speeds = {job['id']: speed_lines(con, job) for job in jobs if job.get('speed')}
    finally:
        con.close()
    running = [job for job in jobs if job['status'] == 'running']
    places = {job['id']: place for job, place in jobline.numbered(jobs)}
    waiting = [job for job, _ in jobline.numbered(jobs)]
    ended = sorted((job for job in jobs if job['status'] in q.ENDED), key=lambda job: -(job['finished_ts'] or 0))
    print(state.summary())
    if state.first():
        print(state.first())
    if state.config.warning():
        print(f"WARNING: {state.config.warning()}")
    for title, group in (('running', running), ('waiting', waiting), ('finished', ended)):
        if not group:
            continue
        print(f"{title}:")
        for job in group:
            lines = q.describe(job, now, places.get(job['id']))
            if job['status'] == 'queued':
                lines.insert(3, job['waits'])
            lines[3:3] = [*speeds.get(job['id'], []), *([health_line(job)] if health_line(job) else [])]
            print(f"  #{job['id']} {lines[0]}")
            for line in lines[1:]:
                if line:
                    print(f"      {line}")
    if not jobs:
        print("the queue is empty")
    return 0


def speed_lines(con, job: dict) -> list[str]:
    """A training's speed in ``triforce job list``: running, its steps a second against its normal
    (``jobspeed.speed_line``) and SLOW when it is; ended, its verdict (``jobspeed.final_line``)."""
    if job['status'] == 'running':
        return [line for line in (jobspeed.speed_line(job), jobspeed.slow_line(con, job)) if line]
    if job['status'] in q.ENDED:
        line = jobspeed.final_line(con, job)
        return [f"speed {line.split(' speed: ', 1)[-1]}"] if line else []
    return []


def cmd_history(args) -> int:
    """``triforce job history``: the queue's record of every ended job (``jobqueue.past``), newest last; with
    ``--waits`` how long each priority waited (``jobqueue.waits_by_number``)."""
    con = q.connect()
    try:
        rows = q.past(con, None if args.since is None else time.time() - args.since, args.agent)
    finally:
        con.close()
    if args.waits:
        waits = q.waits_by_number(rows)
        if args.json:
            print(json.dumps(waits, indent=1))
            return 0
        print(f"{'priority':>8s} {'jobs':>5s} {'median wait':>12s} {'9 in 10 under':>14s} {'longest':>8s}")
        for row in waits:
            print(f"{row['priority']:8d} {row['jobs']:5d} {q.short(row['median']):>12s} {q.short(row['most']):>14s} "
                  f"{q.short(row['longest']):>8s} (#{row['job']})")
        return 0
    if args.json:
        print(json.dumps(rows, indent=1))
        return 0
    print(f"{'id':>5s} {'queued':19s} {'waited':>7s} {'ran':>7s} {'est':>7s} {'priority':>8s} {'place':10s} "
          f"{'card':>7s} {'status':11s} job / command")
    for row in rows:
        print(f"{row['id']:5d} {(q.iso(row['queued_ts']) or '?')[:19]:19s} {q.short(row['waited']):>7s} "
              f"{q.short(row['ran']):>7s} {q.short(row['estimate']):>7s} "
              f"{'-' if row['priority'] is None else row['priority']:>8} {row['place'] or '-':10s} "
              f"{'-' if not row['gpu_peak_mb'] else gpu.gigabytes(row['gpu_peak_mb']):>7s} "
              f"{row['status']:11s} {row['name']}  {row['what']}")
        for line in q.flag_lines(row):
            print(f"{'':5s} {line}")
    return 0


def cmd_speed(args) -> int:
    """``triforce job speed [JOB...] [--last N] [--since DURATION] [--series JOB] [--backfill]``: trainings' steps a
    second from the queue's db alone (round40.md "Steps a second on record"): per training its shape, start, end,
    steps, mean steps a second (and a game), its normal, IN or OUT OF BOUNDS (a running one: SLOW now or not) and
    the jobs beside it; ``--series``: one training's samples (time, steps, rates, load, the jobs running then)."""
    con = q.connect()
    try:
        if args.backfill:
            with q.transaction(con, q.LOCKED_SECONDS, say):
                filled = jobspeed.backfill(con, q.detached_dir())
            print(f"backfilled {filled} trainings")
            return 0
        if args.series is not None:
            found = q.read_jobs(con, 'id = ?', (args.series,))
            if not found:
                raise JobError(f"no job #{args.series}")
            job = found[0]
            print(f"#{job['id']} {job.get('name')} [{(job.get('speed') or {}).get('shape', 'no speed reported')}]")
            print(f"{'time':19s} {'steps':>11s} {'steps/s':>8s} {'iteration':>9s} {'mean':>7s} {'rollout':>7s} "
                  f"{'load':>5s} {'trainings':>9s}  beside")
            for row in jobspeed.samples(con, job['id']):
                print(f"{(q.iso(row['ts']) or '?')[:19]:19s} {row['steps']:11,.0f} {jobspeed.sps(row['rate']):>8s} "
                      f"{jobspeed.sps(row['sps']):>9s} {jobspeed.sps(row['mean']):>7s} "
                      f"{jobspeed.sps(row['rollout']):>7s} {'?' if row['load'] is None else f'{row['load']:.1f}':>5s} "
                      f"{row['trainings']:9d}  {' '.join(f'#{i}' for i in row['others'])}")
            return 0
        if args.jobs:
            jobs = [job for job in q.read_jobs(con, f"id IN ({', '.join('?' * len(args.jobs))})", tuple(args.jobs))]
        else:
            since = None if args.since is None else time.time() - args.since
            jobs = q.read_jobs(con, "speed IS NOT NULL" + ('' if since is None else
                                                           " AND (finished_ts IS NULL OR finished_ts >= ?)"),
                               () if since is None else (since,))
            if args.since is None or args.last is not None:
                jobs = jobs[-(args.last or 10):]
        for job in jobs:
            report = job.get('speed') or {}
            if not report:
                print(f"#{job['id']} {job.get('name')}: no steps a second on record (not a training, or older code)")
                continue
            end = 'running' if job['status'] == 'running' else (q.iso(job.get('finished_ts')) or '?')[:16]
            print(f"#{job['id']} {job.get('name')} [{report.get('shape')}] {job['status']}")
            peak = job.get('gpu_peak_mb')
            print(f"    {(q.iso(job.get('admitted_ts')) or '?')[:16]} to {end}, {report.get('steps') or 0:,.0f} steps"
                  + ('' if peak is None else f", GPU memory peak {gpu.gigabytes(peak)}")
                  + ('' if not report.get('backfilled') else ' (backfilled from its run folder: no load average)'))
            line = jobspeed.final_line(con, job) or ''
            print(f"    {line.split(' speed: ', 1)[-1]}")
            if job['status'] == 'running':
                print(f"    now: {jobspeed.slow_line(con, job) or jobspeed.speed_line(job)}")
    finally:
        con.close()
    return 0


def cmd_priority(args) -> int:
    """``triforce job priority ID N --agent A`` (``jobline.set_priority``); prints the line as it then stands."""
    directory = q.queue_dir()
    con = q.connect(directory)
    try:
        try:
            job = jobline.set_priority(con, directory, args.job, args.priority, args.agent)
        except jobline.PriorityError as error:
            raise JobError(str(error)) from error
        with q.transaction(con, q.LOCKED_SECONDS, say):
            now = time.time()
            q.sweep(con, directory, now)
            state = jobline.survey(con, directory, now)
    finally:
        con.close()
    print(f"#{job['id']} {job.get('name') or '?'} has priority {args.priority}; the line now:")
    for waiting, place in jobline.numbered(state.jobs):
        print(f"  {f'{place:2d}.' if place else ' -.'} #{waiting['id']} {waiting.get('name') or '?'}  "
              f"{q.tags(waiting, now, place)}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    head, extra = (argv[:argv.index('--')], argv[argv.index('--') + 1:]) if '--' in argv else (argv, [])
    args = build_parser().parse_args(head)
    try:
        if getattr(args, 'detach', False):
            return detach(args, head, extra)
        if args.verb == 'run':
            return cmd_run(args, extra)
        if extra and args.verb in ('setup', 'list', 'progress', 'history', 'wait', 'doctor', 'priority', 'speed'):
            raise JobError(f"{args.verb} takes nothing after --")
        verbs = {'golden': cmd_golden, 'build': cmd_build, 'test': cmd_test}
        if args.verb in verbs:
            return verbs[args.verb](args, extra)
        return {'setup': cmd_setup, 'list': cmd_list, 'progress': cmd_progress, 'history': cmd_history,
                'wait': cmd_wait, 'doctor': cmd_doctor, 'priority': cmd_priority,
                'speed': cmd_speed}[args.verb](args)
    except (JobError, q.OldQueue) as error:
        print(f"triforce job: error: {error}", file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())

"""Which job starts next: one line, one number (docs/job-queue.md; the owner's design of Dec 26).

**The line.**  ``--priority N``: 0 needed now, 1 short and holding somebody up, 2 normal, 3 and more when there is
room.  The lowest number first, within a number first come first served (``line``: by the job's id, which no clock
moves).  A job that waits for its ``--after`` jobs keeps its place and is passed until they have ended.

**A decision** (``decide``) walks the line and starts the first job that may start now:

- *Slots.*  Regular slots take any job, fast slots only 0 and 1.  Each opens under a load average (1 minute) of its
  own, the first of each kind at any.  A 0 needs no slot (``NO_SLOT``) unless the load is over the urgent line.
- *Graphics memory.*  Every job that uses the card has a need (``vram``).  All of ours together stay within one
  number, and the card itself must have the room: what is free now, less what our running jobs have asked for and not
  taken yet.  So the player, another project and jobs that asked for nothing count too.
- *One start every 20 seconds*, since the load average lags; a 0 doesn't wait for it.
- *A job too big for the memory that is left is not passed forever*: once the first of them has a slot and no memory,
  a job behind it that uses the card starts only if it will have ended before the big one could start (``soonest``,
  by the running jobs' time left).  While only other programs hold the card nobody knows when that is, and jobs that
  fit go ahead.  Slots are not kept for anyone.

One job starts in a decision; the others are looked at again a second later.  Every wrapper makes the same decision and
starts its own job when it is the one; a wrapper that doesn't answer (suspended) is passed after ``OFFER_SECONDS``.

**The settings** are the owner's file ``queues.yaml`` beside ``queue.db`` (``Config``, ``DEFAULT_TEXT``), read again at
every decision; a file that can't be read or breaks a rule is ignored, loudly, and the settings last in force stay."""

import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

from . import gpu
from . import jobqueue as q

CONFIG_NAME = 'queues.yaml'
LOADAVG_FILE = '/proc/loadavg'
LOADAVG_ENV = 'TRIFORCE_LOADAVG'    # another file of /proc/loadavg's form: the tests' made-up load
CARD_SECONDS = 5.0                  # a reading of the card is good this long for a start
SHOWN_SECONDS = 30.0                # ... and this long for showing the line
OFFER_SECONDS = 30.0                # a job whose turn it is and whose wrapper doesn't take it is passed after this
NO_SLOT = 'no-slot'                 # the place of a 0 that runs beside the slots
FOREVER = float('inf')

# ------------------------------------------------------------------------------------------------ the settings

DEFAULT_TEXT = """\
# The machine's job line (`triforce job`; docs/job-queue.md).  Read again at every check, once a second: a saved
# change counts at once.  A file with a mistake is ignored, and `triforce job list` and the training GUI say why.

# Regular slots: how many jobs run at once.  Each opens while the load average (1 minute) is under its number.
regular-slots: [always, 50, 45, 35]

# Fast slots: only for jobs of priority 0 and 1.
fast-slots: [always, 45]

# A job of priority 0 needs no slot: it starts at once unless the load average is over this.
urgent-load: 75

# At most one start in this time, because the load average lags.  A priority 0 doesn't wait for it.
start-every: 20s

# Graphics memory for all our jobs together.  The card has 24 GB: the rest is for the desktop, the player and others.
graphics-memory: 19G

# A `run` of priority 1 is stopped after this long, and refused if it is expected to take longer.
short-job: 30m

# Share of the processor and the disk for priority 0, 1, 2, and 3 and more.  Any program of
# yours has 100, the players and the training GUI 1000.
cpu-share: [100, 100, 100, 10]
"""


class ConfigError(ValueError):
    """A settings file this code refuses; the message names the line, the key and what is allowed."""


def memory(text) -> Optional[float]:
    """``6G``, ``6.5GB``, ``900M`` -> megabytes; None for anything else (a bare number has no unit)."""
    found = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*([GgMm])[Bb]?\s*', text if isinstance(text, str) else '')
    return None if not found else float(found.group(1)) * (1024 if found.group(2) in 'Gg' else 1)


@dataclass(frozen=True)
class Config:
    """The settings in force.  ``regular`` and ``fast``: the load average each slot opens under (None: always);
    ``memory`` in megabytes, times in seconds.  ``path``, the file; ``source``: 'file', 'default' (no file, or an
    ignored one with nothing kept) or 'last good'; ``ignored``: why the file is ignored (None while it isn't)."""
    regular: tuple = (None, 50.0, 45.0, 35.0)
    fast: tuple = (None, 45.0)
    urgent_load: float = 75.0
    start_every: float = 20.0
    memory: float = 19 * 1024.0
    short_job: float = 1800.0
    cpu_share: tuple = (100, 100, 100, 10)
    path: Optional[Path] = None
    source: str = 'default'
    ignored: Optional[str] = None

    def slots(self, priority: int) -> list[tuple[str, Optional[float]]]:
        """The slots a job of ``priority`` may take, in the order it tries them: [(name, the load it opens under)]."""
        fast = [(f'fast-{index}', line) for index, line in enumerate(self.fast, 1)] if priority <= q.SHORT else []
        return fast + [(f'regular-{index}', line) for index, line in enumerate(self.regular, 1)]

    def share(self, priority: int) -> int:
        return self.cpu_share[min(priority, len(self.cpu_share) - 1)]

    def warning(self) -> Optional[str]:
        if self.ignored is None:
            return None
        return (f"{self.path} is ignored ({self.ignored}): "
                + ('the settings last in force stay' if self.source == 'last good' else 'the default is in force'))


def _number(text: str, low: float, high: float) -> Optional[float]:
    value = float(text) if re.fullmatch(r'\d+(\.\d+)?', text) else None
    return value if value is not None and low <= value <= high else None


def _slots(text: str) -> Optional[tuple]:
    parts = [part.strip() for part in text[1:-1].split(',')] if text[:1] == '[' and text[-1:] == ']' else []
    lines = tuple(None if part == 'always' else _number(part, 1, 1000) for part in parts)
    good = 1 <= len(parts) <= 16 and all(line is not None or part == 'always' for line, part in zip(lines, parts))
    return lines if good and lines[0] is None else None


def _shares(text: str) -> Optional[tuple]:
    parts = [part.strip() for part in text[1:-1].split(',')] if text[:1] == '[' and text[-1:] == ']' else []
    shares = [_number(part, 1, 100) for part in parts]
    return tuple(int(share) for share in shares) if len(shares) == 4 and None not in shares else None


def _time(low: float, high: float):
    def read(text: str) -> Optional[float]:
        value = 0.0 if text == '0' else q.seconds(text)
        return value if value is not None and low <= value <= high else None
    return read


def _memory(text: str) -> Optional[float]:
    value = memory(text)
    return value if value is not None and 1024 <= value <= 1024 ** 2 else None


# key -> (the field, its reader, what is allowed)
SETTINGS = {
    'regular-slots': ('regular', _slots, "a list of 1 to 16 load averages, the first `always`: [always, 50, 45, 35]"),
    'fast-slots': ('fast', _slots, "a list of 1 to 16 load averages, the first `always`: [always, 45]"),
    'urgent-load': ('urgent_load', lambda text: _number(text, 1, 1000), "a load average, 1 to 1000"),
    'start-every': ('start_every', _time(0, 3600), "a time up to an hour, with its unit (20s, 1m), or 0"),
    'graphics-memory': ('memory', _memory, "an amount with its unit (19G)"),
    'short-job': ('short_job', _time(60, 86400), "a time from a minute to a day, with its unit (30m)"),
    'cpu-share': ('cpu_share', _shares, "four whole numbers from 1 to 100: [100, 100, 100, 10]"),
}


def parse_config(text: str) -> Config:
    """The settings of a file's text (one ``key: value`` a line, comments after ``#``; a key left out keeps its
    default), or a ``ConfigError``."""
    found: dict = {}
    for number, raw in enumerate(text.splitlines(), 1):
        body = re.sub(r'(^|\s)#.*', '', raw).strip()
        if not body:
            continue
        key, colon, value = body.partition(':')
        if not colon or key not in SETTINGS:
            raise ConfigError(f"line {number}: '{body}' is not one of the settings ({', '.join(SETTINGS)})")
        name, read, allowed = SETTINGS[key]
        if name in found:
            raise ConfigError(f"line {number}: {key} is there twice")
        found[name] = read(value.strip())
        if found[name] is None:
            raise ConfigError(f"line {number}: {key}: {value.strip() or 'nothing'}: {allowed}")
    return Config(**found)


def config_path(directory: Optional[Path] = None) -> Path:
    return Path(directory or q.queue_dir()) / CONFIG_NAME


def load_config(directory: Optional[Path] = None, con: Optional[sqlite3.Connection] = None) -> Config:
    """The settings in force now: the file's; the default without a file; with a file that is refused the ones last in
    force, which every read that found a good file keeps in the database, so every wrapper stays with the same.
    ``con`` inside a transaction; without it a refused file falls back to the default."""
    path = config_path(directory)
    try:
        text = path.read_text(encoding='utf-8')
        config = replace(parse_config(text), path=path, source='file')
    except FileNotFoundError:
        text, config = DEFAULT_TEXT, Config(path=path)
    except (OSError, UnicodeError, ConfigError) as error:
        problem = str(error) if isinstance(error, ConfigError) else f"it can't be read: {error}"
        kept = None if con is None else q.setting(con, 'queue')
        if kept is None:
            return Config(path=path, ignored=problem)
        try:
            return replace(parse_config(kept[0]), path=path, source='last good', ignored=problem)
        except ConfigError:             # kept by code of another version, with settings this one doesn't know
            return Config(path=path, ignored=problem)
    if con is not None:
        kept = q.setting(con, 'queue')
        if kept is None or kept[0] != text:
            q.set_setting(con, 'queue', text, time.time())
    return config


# ------------------------------------------------------------------------------------------------ the line

def after_pending(job: dict) -> bool:
    """A waiting job whose ``--after`` jobs have not all ended (its ``ready_ts`` unset)."""
    return bool(job.get('after')) and job.get('ready_ts') is None


def line(jobs: list[dict]) -> list[dict]:
    """The waiting jobs in the order they start: by priority, then by when they joined.  A row without a priority, of
    code from before the one line, never starts (``jobqueue.GUARDS``) and is not in it."""
    return sorted((job for job in jobs if job.get('status') == 'queued' and job.get('priority') is not None),
                  key=lambda job: (job['priority'], job['id']))


def numbered(jobs: list[dict]) -> list[tuple]:
    """``line`` as [(job, its place)]: numbered from 1, a job that waits for its ``--after`` jobs None; after them the
    waiting jobs that never start (``line``), without one."""
    out, place = [], 0
    for job in line(jobs):
        place += not after_pending(job)
        out.append((job, None if after_pending(job) else place))
    return out + [(job, None) for job in jobs if job.get('status') == 'queued' and job.get('priority') is None]


@dataclass
class After:
    """Where a waiting job's ``--after`` stands (``after_states``): ``pending``, the jobs it still waits for, each
    (id, name, status); ``failed``, why an ``--after-ok`` job will not run (None while it may)."""
    pending: list = field(default_factory=list)
    failed: Optional[str] = None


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
        f"SELECT id, name, status, exit_code, finished_ts FROM jobs WHERE id IN ({', '.join('?' * len(ids))})", ids)}
    states = {}
    for job in waiting:
        named = [rows.get(job_id, {'id': job_id, 'name': None, 'status': 'gone', 'exit_code': None,
                                   'finished_ts': None})
                 for job_id in job['after']]
        state = After(pending=[(row['id'], row['name'] or '?', row['status']) for row in named
                               if row['status'] in q.LIVE])
        if not state.pending:
            bad = [row for row in named if row['status'] != 'completed'] if job.get('after_ok') else []
            if bad:
                state.failed = ', '.join(f"#{row['id']} {row['status']}"
                                         + ('' if row['exit_code'] is None else f" (exit {row['exit_code']})")
                                         for row in bad)
            elif job.get('ready_ts') is None:
                job['ready_ts'] = max([job.get('queued_ts') or 0.0, *(row['finished_ts'] or 0.0 for row in named)])
                q.update(con, job['id'], ready_ts=job['ready_ts'])
        states[job['id']] = state
    return states


# ------------------------------------------------------------------------------------------------ a decision

def charge(job: dict) -> float:
    """The graphics memory a running job counts for: what it asked for, or what it holds when that is more (a job that
    asked for nothing; one queued before the cutover, by its training's own report)."""
    seen = job.get('gpu_mb')
    if seen is None:
        seen = (job.get('speed') or {}).get('gpu_mb')
    return max(job.get('vram') or 0.0, seen or 0.0)


def promised(running: list[dict]) -> float:
    """What the running jobs may still take of the graphics memory they asked for."""
    return sum(charge(job) - (job.get('gpu_mb') or 0.0) for job in running if job.get('vram'))


def on_card(free: float, others: float) -> str:
    """``16.1 GB free on the card, 15.5 GB of it promised to running jobs``."""
    return f"{gpu.gigabytes(free)} free on the card" + (
        '' if others < 100 else f", {gpu.gigabytes(others)} of it promised to running jobs")


def length(config: Config, job: dict) -> float:
    """How long a waiting job will run at most as far as anyone knows: its estimate, or when it is stopped."""
    known = [value for value in (job.get('estimate'), stop_after(config, job)) if value]
    return min(known) if known else FOREVER


def left(job: dict, now: float) -> float:
    """A running job's time left: by its progress, else its estimate, else its timeout, and never past the timeout."""
    ran = max(0.0, now - (job.get('admitted_ts') or now))
    stop = FOREVER if not job.get('timeout') else max(0.0, job['timeout'] - ran)
    known = q.time_left(job, now)
    return stop if known is None else min(known, stop)


class Memory:
    """The graphics memory of one decision: ``left`` of our budget, and ``free``, what the card has less what our
    running jobs may still take of what they asked for (infinite while the card can't be read)."""

    def __init__(self, config: Config, running: list[dict], card: Optional[gpu.Card]):
        self.total = config.memory
        self.running = running
        self.left = config.memory - sum(charge(job) for job in running)
        self.promised = promised(running)
        self.card_free = FOREVER if card is None or card.free is None else card.free
        self.free = self.card_free - self.promised

    def fits(self, need: float) -> bool:
        return need <= self.left and need <= self.free

    def take(self, need: float):
        self.left -= need
        self.free -= need
        self.promised += need

    def soonest(self, need: float, now: float) -> tuple[Optional[float], Optional[dict]]:
        """(when ``need`` could fit, the job whose end makes the room), by the running jobs' time left; (None, None)
        when all of them ending would not make it, or nobody knows when they will."""
        have, free = self.left, self.free
        for ends, job in sorted(((now + left(job, now), job) for job in self.running if charge(job)),
                                key=lambda pair: (pair[0], pair[1]['id'])):
            have, free = have + charge(job), free + charge(job)
            if need <= have and need <= free:
                return (None, None) if ends == FOREVER else (ends, job)
        return None, None


@dataclass(frozen=True)
class Machine:
    """What a decision goes by besides the jobs: the 1-minute load average (None: it can't be read), the card's last
    reading (None: it hasn't been asked lately) and when the last job started."""
    load: Optional[float] = None
    card: Optional[gpu.Card] = None
    last_start: Optional[float] = None


@dataclass
class Decision:
    """``start``: the job that starts now (None: none does) in ``place``; ``ask``: whose start waits for a reading of
    the card alone; ``holds``: {job id: (a word, a sentence)}, what each other waiting job waits for."""
    start: Optional[int] = None
    place: Optional[str] = None
    ask: Optional[int] = None
    holds: dict = field(default_factory=dict)


def slot(config: Config, job: dict, taken: set, load: Optional[float]) -> tuple[Optional[str], str, str]:
    """(the place ``job`` may take now, '', ''), or (None, what it waits for in a word and in a sentence)."""
    slots = config.slots(job['priority'])
    for name, opens in slots:
        if name not in taken and (opens is None or (load is not None and load < opens)):
            return name, '', ''
    now = "the load average can't be read" if load is None else f"it is {load:.1f}"
    if job['priority'] == q.URGENT:
        if load is None or load <= config.urgent_load:
            return NO_SLOT, '', ''
        return None, 'load', f"waits for a load average of {config.urgent_load:g} or less ({now})"
    shut = [(opens, name) for name, opens in slots if name not in taken]
    if not shut:
        return None, 'slot', f"waits for a slot (all {len(slots)} are taken)"
    opens, name = max(shut)
    return None, 'load', (f"waits for a slot ({len(slots) - len(shut)} of {len(slots)} are taken; {name} opens under "
                          f"load {opens:g}, {now})")


def decide(config: Config, jobs: list[dict], machine: Machine, now: float, passed: Optional[int] = None) -> Decision:
    """The first job of the line that may start now (the module's rules), and what each other one waits for.  ``jobs``:
    the live ones; ``passed``: a job whose turn it was and whose wrapper didn't take it."""
    running = [job for job in jobs if job['status'] == 'running']
    taken = {job.get('place') for job in running}
    room = Memory(config, running, machine.card)
    since = None if machine.last_start is None else now - machine.last_start
    gap = since is not None and 0 <= since < config.start_every
    found = Decision()
    first: Optional[tuple] = None   # the first job that has a slot, no memory and a time when it will: (job, when)
    for job in line(jobs):
        if after_pending(job):
            continue
        if job['id'] == passed:
            found.holds[job['id']] = ('wrapper', "is passed: it is its turn and its wrapper doesn't answer")
            continue
        place, word, text = slot(config, job, taken, machine.load)
        need = job.get('vram') or 0.0
        if place is not None and need:
            word, text, blocked = _memory_hold(job, need, length(config, job), room, first, now)
            if blocked is not None and first is None:
                first = (job, blocked)
        if not word and gap and job['priority'] > q.URGENT:
            word, text = 'start', (f"starts next: one start every {q.duration(config.start_every)}, the last was "
                                   f"{q.duration(since)} ago")
        if not word and need and machine.card is None and found.ask is None and found.start is None:
            found.ask = job['id']
        if not word and (found.start is not None or found.ask is not None):
            word, text = 'start', f"starts after #{found.start or found.ask}, which is ahead in the line"
        if word:
            found.holds[job['id']] = (word, text)
            continue
        found.start, found.place = job['id'], place
        taken.add(place)
        room.take(need)
        gap, since = config.start_every > 0, 0.0
    if found.ask is not None:
        found.holds.pop(found.ask, None)
    return found


def _memory_hold(job: dict, need: float, runs: float, room: Memory, first: Optional[tuple], now: float) -> tuple:
    """(a word, a sentence, when there is room where that is known): what the graphics memory has against ``job``,
    which ``runs`` that long, starting now; ('', '', None) for nothing."""
    size = gpu.gigabytes(need)
    if need > room.total:
        return 'memory', f"can never start: it needs {size} of graphics memory, and all jobs together have " \
                         f"{gpu.gigabytes(room.total)}", None
    if not room.fits(need):
        when, ending = room.soonest(need, now)
        why = (f"{gpu.gigabytes(max(0.0, room.left))} of our {gpu.gigabytes(room.total)} are left" if need > room.left
               else on_card(room.card_free, room.promised))
        soon = ("; nobody knows when the other programs give more back" if when is None
                else f"; room in about {q.duration(when - now)}, when #{ending['id']} ends")
        return 'memory', f"waits for graphics memory: it needs {size}, {why}{soon}", when
    if first is not None and now + runs > first[1]:
        return 'memory', (f"waits behind #{first[0]['id']}, which needs the graphics memory in about "
                          f"{q.duration(first[1] - now)}: this one would still run then"), None
    return '', '', None


# ------------------------------------------------------------------------------------------------ a wrapper's turn

def read_load() -> Optional[float]:
    """The machine's 1-minute load average; None when it can't be read."""
    try:
        return float(Path(os.environ.get(LOADAVG_ENV) or LOADAVG_FILE).read_text(encoding='utf-8').split()[0])
    except (OSError, ValueError, IndexError):
        return None


def kept_card(con: sqlite3.Connection, now: float, good: float = CARD_SECONDS) -> Optional[gpu.Card]:
    """The card's reading every wrapper goes by while it is ``good``, None once it is too old."""
    kept = q.setting(con, 'card')
    if kept is None or not 0 <= now - kept[1] < good:
        return None
    return gpu.Card(kept[1], *json.loads(kept[0]))


def keep_card(con: sqlite3.Connection, card: gpu.Card):
    q.set_setting(con, 'card', json.dumps([card.total, card.free]), card.ts)


def machine_now(con: sqlite3.Connection, now: float, good: float = CARD_SECONDS) -> Machine:
    """The machine as a decision sees it (``good``: how old the card's reading may be).  Inside a transaction."""
    last = con.execute("SELECT MAX(admitted_ts) FROM jobs WHERE (status = 'running' OR finished_ts >= ?) AND "
                       "admitted_ts <= ?", (now - 3600.0, now)).fetchone()[0]
    return Machine(read_load(), kept_card(con, now, good), last)


@dataclass
class Turn:
    """A waiting job's turn: the ``place`` it takes now (None: it waits, for what ``hold`` says in a word and ``waits``
    in a sentence), ``ask``: only a reading of the card is missing; ``ahead``: the jobs before it in the line; ``skip``:
    why an ``--after-ok`` job will never run; ``config``: the settings it was decided by."""
    config: Config
    place: Optional[str] = None
    ask: bool = False
    hold: str = ''
    waits: str = ''
    ahead: list = field(default_factory=list)
    skip: Optional[str] = None

    def reason(self, job: dict) -> str:
        parts = [self.waits]
        if job.get('estimate') is not None:
            parts.append(f"estimated {q.duration(job['estimate'])}")
        if self.ahead:
            names = ', '.join(q.label(other) for other in self.ahead[:5])
            more = f" and {len(self.ahead) - 5} more" if len(self.ahead) > 5 else ''
            parts.append(f"{len(self.ahead)} ahead in the line ({names}{more})")
        if self.config.ignored:
            parts.append(self.config.warning())
        return '; '.join(parts)


def _offered(con: sqlite3.Connection, job_id: Optional[int], now: float) -> bool:
    """Notes whose turn it is, and says whether it has been ``job_id``'s for longer than ``OFFER_SECONDS``."""
    value = None if job_id is None else str(job_id)
    kept, since = q.setting(con, 'offer') or (None, now)
    if kept != value or since > now:
        q.set_setting(con, 'offer', value, now)
        return False
    return value is not None and now - since > OFFER_SECONDS


def _hold_after(job: dict, state: Optional[After]) -> tuple[str, str]:
    if state is not None and state.failed:
        return 'after', f"will not run: {state.failed}, and --after-ok asks each to complete"
    pending = state.pending if state is not None else [(job_id, '?', '?') for job_id in job['after']]
    return ('after ' + ' '.join(f'#{job_id}' for job_id, _, _ in pending),
            f"waits for {' and '.join(f'#{job_id} {name} ({status})' for job_id, name, status in pending)} to end "
            f"(--after{'-ok' if job.get('after_ok') else ''})")


def turn(con: sqlite3.Connection, directory: Path, job_id: int, now: Optional[float] = None) -> Turn:
    """``job_id``'s turn now: the dead swept, the settings read, the ``--after`` jobs looked at, the line decided.  Call
    inside a transaction; the caller marks the row running (or, for a ``skip``, ends it; or, for an ``ask``, reads the
    card, keeps it with ``keep_card`` and comes back)."""
    now = time.time() if now is None else now
    q.sweep(con, directory, now)
    jobs = q.read_jobs(con, "status IN ('queued', 'running')")
    mine = next((job for job in jobs if job['id'] == job_id), None)
    if mine is None:
        raise LookupError(f"job {job_id} is not in the queue any more")
    config = load_config(directory, con)
    after = after_states(con, jobs).get(job_id)
    if after is not None and after.failed:
        return Turn(config, skip=f"not run: {after.failed}, and --after-ok asks each to complete")
    machine = machine_now(con, now)
    found = decide(config, jobs, machine, now)
    next_up = found.start if found.start is not None else found.ask
    if _offered(con, next_up, now) and next_up != job_id:
        found = decide(config, jobs, machine, now, passed=next_up)
    if found.start == job_id:
        return Turn(config, place=found.place)
    if after_pending(mine):
        return Turn(config, None, False, *_hold_after(mine, after))
    ordered = [job for job in line(jobs) if not after_pending(job)]
    ahead = ordered[:next(index for index, job in enumerate(ordered) if job['id'] == job_id)]
    return Turn(config, None, found.ask == job_id, *found.holds.get(job_id, ('', '')), ahead)


# ------------------------------------------------------------------------------------------------ the line as it stands

@dataclass
class Survey:
    """The line as it stands (``survey``), for ``triforce job list`` and the training GUI: the settings, the live jobs
    (each waiting one with its ``hold`` and ``waits``), the machine."""
    config: Config
    jobs: list
    machine: Machine

    def running(self) -> list:
        return [job for job in self.jobs if job['status'] == 'running']

    def summary(self) -> str:
        """``regular slots 2 of 4 · fast slots 0 of 2 · load 41.2 · graphics memory 12.3 of 19.0 GB``."""
        places = [job.get('place') or '' for job in self.running()]
        parts = []
        for kind, slots in (('regular', self.config.regular), ('fast', self.config.fast)):
            names = {f'{kind}-{index}' for index in range(1, len(slots) + 1)}
            parts.append(f"{kind} slots {sum(place in names for place in places)} of {len(slots)}")
        beside = sum(place == NO_SLOT for place in places)
        if beside:
            parts.append(f"{beside} without a slot")
        load = '?' if self.machine.load is None else f'{self.machine.load:.1f}'
        used = sum(charge(job) for job in self.running())
        parts += [f"load {load}", f"graphics memory {used / 1024:.1f} of {gpu.gigabytes(self.config.memory)}"]
        card = self.machine.card
        if card is not None:
            parts.append("the card can't be read" if card.free is None else
                         on_card(card.free, promised(self.running())))
        return ' · '.join(parts)

    def first(self) -> str:
        """Why the first job of the line waits, in one line; '' while none waits."""
        waiting = [job for job, place in numbered(self.jobs) if place == 1]
        return '' if not waiting else f"next: {q.label(waiting[0])} {waiting[0]['waits']}"


def survey(con: sqlite3.Connection, directory: Path, now: float, jobs: Optional[list] = None) -> Survey:
    """The line as it stands now; ``jobs``: the queue's rows already read (the live ones are kept, and annotated in
    place), else read here.  Call inside a transaction, after a ``sweep``."""
    jobs = (q.read_jobs(con, "status IN ('queued', 'running')") if jobs is None
            else [job for job in jobs if job.get('status') in q.LIVE])
    config = load_config(directory, con)
    after = after_states(con, jobs)
    machine = machine_now(con, now, SHOWN_SECONDS)
    found = decide(config, jobs, machine, now)
    for job in jobs:
        if job['status'] == 'queued' and job['priority'] is None:
            job['hold'], job['waits'] = 'never', "is of the old queue and never starts: queue it anew"
        elif job['status'] == 'queued':
            job['hold'], job['waits'] = (_hold_after(job, after.get(job['id'])) if after_pending(job)
                                         else found.holds.get(job['id'], ('', 'starts now')))
    return Survey(config, jobs, machine)


def refresh_card(con: sqlite3.Connection, say: Optional[Callable[[str], None]] = None):
    """Reads the card when the last reading is too old, before a ``survey``: outside a transaction, so that nobody waits
    for ``nvidia-smi`` with the database locked."""
    if kept_card(con, time.time()) is None:
        card = gpu.read_card()
        with q.transaction(con, q.LOCKED_SECONDS, say):
            keep_card(con, card)


# ------------------------------------------------------------------------------------------------ another number

class PriorityError(ValueError):
    """A priority that can't be given (the message says why)."""


def leader(agent: Optional[str]) -> bool:
    return (agent or '').strip().lower() in q.LEADERS


def check_priority(config: Config, priority: int, agent: str, verb: str, seconds: float):
    """Refuses a 0 for anybody but the lead and the owner, and a 1 for a ``run`` or a race of more than the short
    job's time (``seconds``: how long it is expected to take)."""
    if priority == q.URGENT and not leader(agent):
        raise PriorityError(f"priority 0 is for the lead and the owner alone ({agent} is neither): 1 is for short "
                            f"things that hold somebody up, 2 for everything else")
    if priority == q.SHORT and verb not in q.TOOL_VERBS and seconds > config.short_job:
        raise PriorityError(f"priority 1 is for jobs of {q.duration(config.short_job)} at most, and this one is "
                            f"expected to take {q.duration(seconds) if seconds < FOREVER else 'who knows how long'}: "
                            f"queue it with --priority 2")


def stop_after(config: Config, job: dict) -> Optional[float]:
    """When ``job`` is stopped: at its timeout, and a ``run`` or a race of priority 1 after the short job's time."""
    stops = [job['timeout']] if job.get('timeout') else []
    if job['priority'] == q.SHORT and job.get('verb') not in q.TOOL_VERBS:
        stops.append(config.short_job)
    return min(stops, default=None)


def set_priority(con: sqlite3.Connection, directory: Path, job_id: int, priority: int, agent: str) -> dict:
    """Gives the waiting job ``job_id`` another number, for ``agent`` (its own jobs; the lead and the owner any); its
    place within the number is still by when it joined.  Returns its row; ``PriorityError`` with why not."""
    with q.transaction(con, q.LOCKED_SECONDS):
        rows = q.read_jobs(con, 'id = ?', (job_id,))
        if not rows:
            raise PriorityError(f"job #{job_id} is not in the queue")
        job = rows[0]
        if job['status'] != 'queued':
            raise PriorityError(f"job #{job_id} is {job['status']}, not waiting: only a waiting job's number changes")
        if job['priority'] is None:
            raise PriorityError(f"job #{job_id} is of the old queue and never starts: queue it anew")
        if not leader(agent) and agent != job['agent']:
            raise PriorityError(f"job #{job_id} is {job['agent']}'s: {agent} changes only its own jobs")
        config = load_config(directory, con)
        known = [value for value in (job.get('estimate'), job.get('timeout')) if value]
        check_priority(config, priority, agent, job['verb'], min(known, default=FOREVER))
        if agent != job['agent']:
            job['flags'] = [*(job.get('flags') or []), {
                'level': 'note', 'code': 'renumbered', 'text': f"priority {job['priority']} to {priority} by {agent}"}]
        job['priority'] = priority
        q.update(con, job_id, priority=priority, flags=job.get('flags'))
    return job

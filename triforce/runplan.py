"""The run plan: each retrain's phases and work items, who owns them, what each waits for and the queue jobs doing the
work (``docs/run-plan.md``).  Standard library only (and ``jobqueue``, ``jobspeed``), so the training GUI imports it.

The record is ``plan.db`` beside the queue's ``queue.db`` (``jobqueue.queue_dir()``): SQLite, WAL, ``synchronous=FULL``,
an append-only ``events`` table (triggers refuse UPDATE and DELETE).  Every write is one ``jobqueue.transaction``
(``BEGIN IMMEDIATE``) that re-reads what it checks, writes, checks the graph for a cycle and appends its events;
a refusal raises ``PlanError`` (exit 2 in the CLI) and changes nothing, a repeat of the caller's own identical change
raises ``AlreadySo`` (exit 3).  Only the stored record is kept: ``derive`` computes every shown state, mark, blocker,
long pole and ETA from it and the queue's rows on every read, ``snapshot`` and ``document`` turn that into the
JSON-safe dict the GUI and the web view draw (``docs/run-plan.md`` "The snapshot"), and ``export_block`` renders the
record (no queue, no clock) into the version's document."""

import difflib
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Union

from . import jobqueue as q
from . import jobspeed

SCHEMA = 1
DB_NAME = 'plan.db'
WHAT = 'plan.db'                      # ``jobqueue.begin``'s name for the file
PATIENCE = 60.0                       # a write waits this long for another writer's lock
BACKUP_DIR = Path('/backup/triforce/plan')
VERSION_RULE = re.compile(r'\d+\.\d+\.\d+\.\d+')
PHASE_KEY = re.compile(r'[a-z][a-z0-9-]{0,23}')
ITEM_KEY = re.compile(r'[a-z][a-z0-9-]{0,39}')
TITLE_MAX = 100
STORED = ('todo', 'doing', 'done', 'cancelled')
SHOWN = ('planned', 'ready', 'in_progress', 'blocked', 'done', 'cancelled')
LINK_KINDS = ('job', 'branch', 'commit', 'doc')
FAILED = ('failed', 'interrupted', 'timeout', q.OVER_BUDGET, 'dead', 'skipped', 'vanished', 'replaced')
# What an item shows (``View.item_look``): its state, but an item in progress by its current jobs: 'in_progress' one
# runs (or the queue can't be read), 'queued' they all wait in the queue, 'no_job' none is queued or running (worked
# by hand, between jobs, results in).
LOOKS = ('planned', 'ready', 'in_progress', 'queued', 'no_job', 'blocked', 'done', 'cancelled')
ICON = {'planned': '○', 'ready': '●', 'in_progress': '▶', 'queued': '◷', 'no_job': '▷', 'blocked': '■', 'done': '✓',
        'cancelled': '✕'}
UNSET = object()

# Migrations: MIGRATIONS[n] takes a schema-n file to n + 1 (added columns and tables only).  None yet.
MIGRATIONS: dict = {}

_TABLES = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE plans (id INTEGER PRIMARY KEY AUTOINCREMENT, version TEXT NOT NULL UNIQUE, title TEXT NOT NULL,
    doc TEXT NOT NULL, status TEXT NOT NULL, created_ts REAL NOT NULL, created_by TEXT NOT NULL);
CREATE TABLE phases (id INTEGER PRIMARY KEY AUTOINCREMENT, plan INTEGER NOT NULL REFERENCES plans(id),
    key TEXT NOT NULL, title TEXT NOT NULL, description TEXT NOT NULL DEFAULT '', position INTEGER NOT NULL,
    removed_ts REAL, created_ts REAL NOT NULL, created_by TEXT NOT NULL);
CREATE UNIQUE INDEX phases_key ON phases (plan, key) WHERE removed_ts IS NULL;
CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, plan INTEGER NOT NULL REFERENCES plans(id),
    phase INTEGER NOT NULL REFERENCES phases(id), key TEXT, title TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
    owner TEXT, state TEXT NOT NULL, hold TEXT, hold_by TEXT, hold_ts REAL, estimate REAL,
    closing INTEGER NOT NULL DEFAULT 0, manual INTEGER NOT NULL DEFAULT 0, position INTEGER NOT NULL,
    created_ts REAL NOT NULL, created_by TEXT NOT NULL, started_ts REAL, started_by TEXT, ended_ts REAL,
    ended_by TEXT, done_note TEXT, cancel_reason TEXT, anyway TEXT);
CREATE UNIQUE INDEX items_key ON items (plan, key) WHERE key IS NOT NULL;
CREATE TABLE deps (item INTEGER NOT NULL REFERENCES items(id), on_item INTEGER NOT NULL REFERENCES items(id),
    created_ts REAL NOT NULL, created_by TEXT NOT NULL, PRIMARY KEY (item, on_item));
CREATE TABLE gates (phase INTEGER NOT NULL REFERENCES phases(id), on_phase INTEGER REFERENCES phases(id),
    on_item INTEGER REFERENCES items(id), created_ts REAL NOT NULL, created_by TEXT NOT NULL,
    CHECK ((on_phase IS NULL) != (on_item IS NULL)));
CREATE TABLE links (id INTEGER PRIMARY KEY AUTOINCREMENT, item INTEGER NOT NULL REFERENCES items(id),
    kind TEXT NOT NULL, value TEXT NOT NULL, job_name TEXT, job_queued_ts REAL, ts REAL NOT NULL, by TEXT NOT NULL,
    answered_ts REAL, answered_event INTEGER, answered_by TEXT, answered_note TEXT, removed_ts REAL, removed_by TEXT);
CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, actor TEXT NOT NULL, plan INTEGER,
    phase INTEGER, item INTEGER, action TEXT NOT NULL, detail TEXT NOT NULL);
CREATE INDEX events_plan ON events (plan, id);
CREATE INDEX events_item ON events (item, id);
CREATE TRIGGER events_no_update BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
CREATE TRIGGER events_no_delete BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
"""


class PlanError(ValueError):
    """A refusal: nothing changed, no event written; the message says what to run instead (the CLI's exit 2)."""


class AlreadySo(PlanError):
    """The caller's own identical change is already in the record (the CLI's exit 3)."""


class Unavailable(PlanError):
    """``plan.db`` can't be used by this code (no file yet, a schema it doesn't know): the GUI draws the message,
    the CLI exits 4 (``triforce job run --item`` then warns and queues the job anyway)."""


# ------------------------------------------------------------------------------------------------ the database

def db_path(directory: Optional[Path] = None) -> Path:
    return Path(directory or q.queue_dir()) / DB_NAME


def code_root() -> Path:
    """The checkout this code is in (the writer's root ``plan new`` records, ``docs/run-plan.md`` §4)."""
    return Path(__file__).resolve().parent.parent


def _schema_message(found: int) -> str:
    if found > SCHEMA:
        return (f"plan.db is schema {found}; this code knows {SCHEMA}: run main's `triforce plan` "
                f"(~/git/triforce/.venv/bin/triforce plan ...), and restart the training GUI from main")
    return (f"plan.db is schema {found}; this code knows {SCHEMA}: run `triforce plan migrate --agent NAME` "
            f"(the lead, from main, after the merge that changed it)")


def _schema_of(con: sqlite3.Connection) -> Optional[int]:
    try:
        row = con.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()
    except sqlite3.OperationalError:
        return None
    return None if row is None else int(row[0])


def _setup(con: sqlite3.Connection):
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA synchronous=FULL')
    con.execute('PRAGMA foreign_keys=ON')


def connect(directory: Optional[Path] = None, check: bool = True, create: bool = True) -> sqlite3.Connection:
    """``plan.db`` in ``directory`` (default ``jobqueue.queue_dir()``), created with this code's schema when it does
    not exist and ``create`` (else ``Unavailable``).  An existing file's schema is never changed here: one other than
    ``SCHEMA`` is refused (``Unavailable``) unless ``check`` is False (``migrate``'s own connection)."""
    path = db_path(directory)
    if not create and not path.is_file():
        raise Unavailable("no run plan yet: `triforce plan new VERSION --agent NAME`")
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=q.BUSY_SECONDS, isolation_level=None)
    try:
        _setup(con)
        if _schema_of(con) is None:
            with q.transaction(con, PATIENCE, what=WHAT):
                if _schema_of(con) is None:
                    if con.execute("SELECT count(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0]:
                        raise PlanError(f"{path} is not a run plan's database (it has tables but no schema)")
                    for statement in _statements(_TABLES):
                        con.execute(statement)
                    con.execute("INSERT INTO meta (key, value) VALUES ('schema', ?)", (str(SCHEMA),))
        found = _schema_of(con)
        if check and found != SCHEMA:
            raise Unavailable(_schema_message(found))
    except BaseException:
        con.close()
        raise
    return con


def _statements(script: str) -> list[str]:
    """``script``'s statements (a trigger's body keeps its own semicolons)."""
    out, current = [], []
    for line in script.strip().splitlines():
        current.append(line)
        text = '\n'.join(current)
        if line.rstrip().endswith(';') and sqlite3.complete_statement(text):
            out.append(text)
            current = []
    return out


def open_readonly(directory: Optional[Path] = None) -> sqlite3.Connection:
    """``plan.db`` opened read-only (``mode=ro``: never created, never written), for the GUI and the web view;
    ``Unavailable`` with the message to draw when there is none or its schema is not this code's."""
    path = db_path(directory)
    if not path.is_file():
        raise Unavailable("no run plan yet: `triforce plan new VERSION --agent NAME`")
    try:
        con = sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=5.0, isolation_level=None)
        con.row_factory = sqlite3.Row
        found = _schema_of(con)
    except sqlite3.Error as error:
        raise Unavailable(f"plan.db can't be read: {error}") from error
    if found != SCHEMA:
        con.close()
        raise Unavailable(_schema_message(found or 0))
    return con


def writer(con: sqlite3.Connection) -> Optional[str]:
    """The checkout whose code writes this database (``meta`` 'writer', recorded by the first ``plan new``)."""
    row = con.execute("SELECT value FROM meta WHERE key = 'writer'").fetchone()
    return None if row is None else row[0]


def check_writer(con: sqlite3.Connection, root: Optional[Path] = None):
    """Refuses a write from code outside the recorded writer's checkout (``docs/run-plan.md`` §4: one code writes)."""
    recorded, root = writer(con), Path(root or code_root()).resolve()
    if recorded is not None and Path(recorded).resolve() != root:
        raise PlanError(f"this code ({root}) does not write plan.db; only {recorded}'s does "
                        f"(run {recorded}/.venv/bin/triforce plan ... instead)")


def migrate(con: sqlite3.Connection, agent: str) -> dict:
    """Takes the file to this code's schema (``MIGRATIONS``), one event; ``AlreadySo`` when it is there."""
    _agent(agent)
    with q.transaction(con, PATIENCE, what=WHAT):
        found = _schema_of(con)
        if found == SCHEMA:
            raise AlreadySo(f"plan.db is already schema {SCHEMA}")
        if found > SCHEMA:
            raise PlanError(_schema_message(found))
        for number in range(found, SCHEMA):
            for statement in MIGRATIONS[number]:
                con.execute(statement)
        con.execute("UPDATE meta SET value = ? WHERE key = 'schema'", (str(SCHEMA),))
        _insert_event(con, time.time(), agent, None, None, None, 'migrate', {'from': found, 'to': SCHEMA})
    return {'ok': True, 'message': f"plan.db migrated from schema {found} to {SCHEMA}"}


def backup(con: sqlite3.Connection, directory: Optional[Path] = None, now: Optional[float] = None) -> Path:
    """A consistent copy of the whole database, history included (``VACUUM INTO``), as
    ``plan-<yymmdd-HHMMSS>.db`` in ``directory`` (default ``BACKUP_DIR``)."""
    directory = Path(directory or BACKUP_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"plan-{datetime.fromtimestamp(now or time.time()).strftime('%y%m%d-%H%M%S')}.db"
    if path.exists():
        raise PlanError(f"{path} exists already; try again in a second")
    con.execute('VACUUM INTO ?', (str(path),))
    return path


# ------------------------------------------------------------------------------------------------ the record

@dataclass
class PlanState:
    """One plan's record as ``load`` read it in one transaction (no events but the renames)."""
    plan: dict
    phases: list                     # not removed, by position
    items: dict                      # id -> row, every item (cancelled too), in phase then position order
    deps: dict                       # item id -> [item ids it depends on]
    dep_rows: list
    gates: dict                      # phase id -> [('phase', id) | ('item', id)]
    links: dict                      # item id -> [link rows], oldest first
    former: list                     # the plan's former versions (rename events), oldest first
    removed_phases: dict = field(default_factory=dict)

    def phase(self, phase_id: int) -> Optional[dict]:
        return next((phase for phase in self.phases if phase['id'] == phase_id), None)

    def phase_key(self, key: str) -> Optional[dict]:
        return next((phase for phase in self.phases if phase['key'] == key), None)

    def phase_items(self, phase_id: int, cancelled: bool = True) -> list:
        return [item for item in self.items.values()
                if item['phase'] == phase_id and (cancelled or item['state'] != 'cancelled')]

    def job_ids(self) -> set:
        return {int(link['value']) for links in self.links.values() for link in links if link['kind'] == 'job'}


def _rows(con, sql: str, args=()) -> list:
    return [dict(row) for row in con.execute(sql, args)]


def _read_state(con: sqlite3.Connection, plan_id: int) -> PlanState:
    plan = con.execute('SELECT * FROM plans WHERE id = ?', (plan_id,)).fetchone()
    if plan is None:
        raise PlanError(f"no plan #{plan_id}")
    phases = _rows(con, 'SELECT * FROM phases WHERE plan = ? AND removed_ts IS NULL ORDER BY position, id', (plan_id,))
    removed = {row['id']: row for row in _rows(con, 'SELECT * FROM phases WHERE plan = ? AND removed_ts IS NOT NULL',
                                                (plan_id,))}
    order = {phase['id']: index for index, phase in enumerate(phases)}
    items = sorted(_rows(con, 'SELECT * FROM items WHERE plan = ?', (plan_id,)),
                   key=lambda item: (order.get(item['phase'], len(order)), item['position'], item['id']))
    dep_rows = _rows(con, 'SELECT deps.* FROM deps JOIN items ON items.id = deps.item WHERE items.plan = ? '
                          'ORDER BY deps.rowid', (plan_id,))
    deps: dict = {}
    for row in dep_rows:
        deps.setdefault(row['item'], []).append(row['on_item'])
    gates: dict = {}
    for row in _rows(con, 'SELECT gates.* FROM gates JOIN phases ON phases.id = gates.phase WHERE phases.plan = ? '
                          'ORDER BY gates.rowid', (plan_id,)):
        gates.setdefault(row['phase'], []).append(('phase', row['on_phase']) if row['on_phase'] is not None
                                                  else ('item', row['on_item']))
    links: dict = {}
    for row in _rows(con, 'SELECT links.* FROM links JOIN items ON items.id = links.item WHERE items.plan = ? '
                          'ORDER BY links.id', (plan_id,)):
        links.setdefault(row['item'], []).append(row)
    former = [json.loads(row['detail'])['old'] for row in con.execute(
        "SELECT detail FROM events WHERE plan = ? AND action = 'plan-rename' ORDER BY id", (plan_id,))]
    return PlanState(dict(plan), phases, {item['id']: item for item in items}, deps, dep_rows, gates, links, former,
                     removed)


def load(con: sqlite3.Connection, plan_id: int) -> PlanState:
    """The plan's record (plans, phases, items, dependencies, gates, links) in one deferred read transaction, so a
    writer's commit can't fall between two of its selects; the events are left out."""
    if con.in_transaction:
        return _read_state(con, plan_id)
    con.execute('BEGIN')
    try:
        return _read_state(con, plan_id)
    finally:
        con.execute('COMMIT')


def list_plans(con: sqlite3.Connection) -> list:
    """Every plan, active first, then by version."""
    plans = _rows(con, 'SELECT * FROM plans')
    return sorted(plans, key=lambda plan: (plan['status'] != 'active', _version_key(plan['version'])))


def _version_key(version: str):
    return tuple(int(part) if part.isdigit() else part for part in version.split('.'))


def load_shown(con: sqlite3.Connection, versions: Iterable[str] = ()) -> list:
    """The states the GUI draws: every active plan, then the closed ones named in ``versions``."""
    wanted = set(versions)
    con.execute('BEGIN')
    try:
        return [_read_state(con, plan['id']) for plan in list_plans(con)
                if plan['status'] == 'active' or plan['version'] in wanted]
    finally:
        con.execute('COMMIT')


def linked_job_ids(states: Iterable[PlanState]) -> set:
    """The queue ids the plans link (removed links included: they are drawn as history)."""
    ids: set = set()
    for state in states:
        ids |= state.job_ids()
    return ids


def read_linked_rows(qcon: sqlite3.Connection, ids: Iterable[int]) -> dict:
    """Inside the caller's own queue transaction: {id: row} (``jobqueue.read_jobs``) of the linked ``ids`` and of
    every running job (the "unplanned" ones)."""
    ids = sorted(set(ids))
    rows = {row['id']: row for row in q.read_jobs(qcon, "status = 'running'")}
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        for row in q.read_jobs(qcon, f"id IN ({','.join('?' * len(chunk))})", tuple(chunk)):
            rows[row['id']] = row
    return rows


def read_linked_jobs(states: Union[PlanState, Iterable[PlanState]], patience: float = 10.0,
                     now: Optional[float] = None, ids: Iterable[int] = ()) -> Optional[dict]:
    """The CLI's queue read (as ``triforce job list``: sweep, then read), with ``patience`` seconds for the queue's
    lock: ``read_linked_rows`` of the plans' links (and of ``ids``, jobs about to be linked), or None when the queue
    could not be read."""
    states = [states] if isinstance(states, PlanState) else list(states)
    try:
        qcon = q.connect(busy=min(1.0, patience))
    except (OSError, sqlite3.Error):
        return None
    try:
        with q.transaction(qcon, patience):
            q.sweep(qcon, q.queue_dir(), now or time.time())
            return read_linked_rows(qcon, linked_job_ids(states) | set(ids))
    except (OSError, sqlite3.Error):
        return None
    finally:
        qcon.close()


def known_agents(con: sqlite3.Connection, rows: Optional[dict] = None) -> set:
    """Every agent name the record knows (owners and actors) and the queue's rows name."""
    names = {row[0] for row in con.execute('SELECT DISTINCT owner FROM items WHERE owner IS NOT NULL')}
    names |= {row[0] for row in con.execute('SELECT DISTINCT actor FROM events')}
    names |= {row.get('agent') for row in (rows or {}).values() if row.get('agent')}
    return names


def near_agent(name: str, known: Iterable[str]) -> Optional[str]:
    """A known name ``name`` nearly is (another case, a typo), None when it is known or near none."""
    known = set(known)
    if name in known:
        return None
    for other in sorted(known):
        if other.lower() == name.lower():
            return other
    close = difflib.get_close_matches(name, sorted(known), n=1, cutoff=0.85)
    return close[0] if close else None


# ------------------------------------------------------------------------------------------------ names

def _suggest(word: str, choices: Iterable[str]) -> str:
    close = difflib.get_close_matches(str(word), sorted(set(choices)), n=3, cutoff=0.5)
    return f" (did you mean {', '.join(close)}?)" if close else ''


def _when(ts: Optional[float]) -> str:
    return '?' if ts is None else datetime.fromtimestamp(ts).strftime('%b %-d %H:%M')


def _date(ts: Optional[float]) -> str:
    return '?' if ts is None else datetime.fromtimestamp(ts).strftime('%b %-d')


def plan_id(con: sqlite3.Connection, version: Optional[str] = None) -> int:
    """The plan named ``version`` (its id); None: the one active plan.  ``PlanError`` for an unknown name (the closest
    ones named), a renamed plan's old name (its new name and when), none active, or two active without a name."""
    if version is None:
        active = _rows(con, "SELECT id, version FROM plans WHERE status = 'active' ORDER BY id")
        if not active:
            raise PlanError("no active plan (`triforce plan new VERSION --agent NAME`, or --plan VERSION for a "
                            "closed one)")
        if len(active) > 1:
            raise PlanError(f"{len(active)} active plans: {', '.join(row['version'] for row in active)}; "
                            f"name one with --plan VERSION (or VERSION:ITEM)")
        return active[0]['id']
    row = con.execute('SELECT id FROM plans WHERE version = ?', (version,)).fetchone()
    if row is not None:
        return row[0]
    for event in con.execute("SELECT * FROM events WHERE action = 'plan-rename' ORDER BY id DESC"):
        detail = json.loads(event['detail'])
        if detail.get('old') == version:
            current = con.execute('SELECT version FROM plans WHERE id = ?', (event['plan'],)).fetchone()[0]
            raise PlanError(f"plan {version} was renamed {detail['new']} at {_when(event['ts'])} (by "
                            f"{event['actor']}); it is {current} now: use --plan {current}")
    names = [row[0] for row in con.execute('SELECT version FROM plans')]
    raise PlanError(f"no plan {version}{_suggest(version, names)}")


def _split_ref(con, ref, plan: Optional[int]) -> tuple:
    text = str(ref).strip()
    if ':' in text:
        version, text = text.split(':', 1)
        named = plan_id(con, version)
        if plan is not None and plan != named:
            raise PlanError(f"{ref} names plan {version}, but the command's plan is another")
        plan = named
    return plan, text.lstrip('#')


def item_id(con: sqlite3.Connection, ref, plan: Optional[int] = None) -> int:
    """The item ``ref`` names: ``57``, ``'#57'``, a key (``teacher-ganon``, in ``plan`` or the one active plan),
    ``VERSION:57`` or ``VERSION:key``."""
    if isinstance(ref, int):
        row = con.execute('SELECT id, plan FROM items WHERE id = ?', (ref,)).fetchone()
        if row is None:
            raise PlanError(f"no item #{ref}")
        if plan is not None and row['plan'] != plan:
            raise PlanError(f"#{ref} is in another plan")
        return ref
    plan, text = _split_ref(con, ref, plan)
    if text.isdigit():
        return item_id(con, int(text), plan)
    plan = plan_id(con) if plan is None else plan
    row = con.execute('SELECT id FROM items WHERE plan = ? AND key = ?', (plan, text)).fetchone()
    if row is not None:
        return row[0]
    keys = [row[0] for row in con.execute('SELECT key FROM items WHERE plan = ? AND key IS NOT NULL', (plan,))]
    titles = {row[0]: row[1] for row in con.execute('SELECT title, id FROM items WHERE plan = ?', (plan,))}
    close = difflib.get_close_matches(text, keys, n=3, cutoff=0.5)
    near_titles = difflib.get_close_matches(text, list(titles), n=2, cutoff=0.6)
    hints = close + [f"{titles[title]} ({title})" for title in near_titles]
    raise PlanError(f"no item {ref} in plan {_version(con, plan)}"
                    + (f" (did you mean {', '.join(map(str, hints))}?)" if hints else ''))


def _version(con, plan: int) -> str:
    row = con.execute('SELECT version FROM plans WHERE id = ?', (plan,)).fetchone()
    return '?' if row is None else row[0]


def _phase_row(con, plan: int, key: str) -> dict:
    row = con.execute('SELECT * FROM phases WHERE plan = ? AND key = ? AND removed_ts IS NULL', (plan, key)).fetchone()
    if row is None:
        keys = [row[0] for row in con.execute('SELECT key FROM phases WHERE plan = ? AND removed_ts IS NULL', (plan,))]
        raise PlanError(f"no phase {key} in plan {_version(con, plan)}{_suggest(key, keys)}")
    return dict(row)


def _agent(agent: Optional[str]) -> str:
    if not agent or not str(agent).strip():
        raise PlanError("--agent NAME is required on every write (your name, as for `triforce job`)")
    if any(char.isspace() for char in agent):
        raise PlanError(f"agent {agent!r}: a name has no spaces")
    return agent


def _title(title: str) -> str:
    title = (title or '').strip()
    if not 1 <= len(title) <= TITLE_MAX or '\n' in title:
        raise PlanError(f"a title is one line of 1-{TITLE_MAX} characters (this one has {len(title)})")
    return title


def _item_key(key: Optional[str]) -> Optional[str]:
    if key is None:
        return None
    if not ITEM_KEY.fullmatch(key):
        raise PlanError(f"item key {key!r}: lowercase letters, digits and dashes, starting with a letter, at most 40")
    return key


def _phase_key(key: str) -> str:
    if not PHASE_KEY.fullmatch(key or ''):
        raise PlanError(f"phase key {key!r}: lowercase letters, digits and dashes, starting with a letter, at most 24")
    return key


def _estimate(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        seconds = q.seconds(str(value))
        if seconds is None:
            raise PlanError(f"estimate {value!r}: give it as 3h, 40m, 1h30m or 90s")
    if seconds <= 0:
        raise PlanError(f"estimate {value!r}: more than nothing")
    return seconds


def label(item: dict) -> str:
    return f"#{item['id']} {item['title']}"


def short_label(item: dict) -> str:
    """``#57 teacher-ganon`` (the key) or ``#57 Teacher: ganon``: the cycle's names."""
    return f"#{item['id']} {item['key'] or item['title']}"


def dur(seconds: Optional[float]) -> str:
    """``45s``, ``40m``, ``4h10m``, ``1h``."""
    if seconds is None:
        return '?'
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f'{seconds}s'
    minutes = int(round(seconds / 60))
    if minutes < 60:
        return f'{minutes}m'
    hours, minutes = divmod(minutes, 60)
    return f'{hours}h' + (f'{minutes:02d}m' if minutes else '')


# ------------------------------------------------------------------------------------------------ the graph

def _node_text(state: PlanState, node: tuple) -> str:
    kind, ident = node
    if kind == 'i':
        item = state.items.get(ident)
        return short_label(item) if item else f"#{ident}"
    phase = state.phase(ident) or state.removed_phases.get(ident) or {'key': f'?{ident}'}
    return f"phase {phase['key']} {'starts' if kind == 's' else 'finished'}"


def ref(node: tuple) -> dict:
    kind, ident = node
    return {'item': ident} if kind == 'i' else {'phase': ident, 'node': 'start' if kind == 's' else 'end'}


class Graph:
    """The plan's graph (``docs/run-plan.md`` §2 "The graph"), edges pointing at what a node waits for: an item at
    its dependencies and its phase's start, a closing item also at the other items of its phase that don't wait for
    it; a phase's start at its gate; its end at its items that are not cancelled.  ``problems`` lists what makes the
    record inconsistent (a cycle among them); ``finished`` is computed only without problems."""

    def __init__(self, state: PlanState):
        self.state = state
        self.problems: list = []
        self.prereq: dict = {}
        self.cycle: Optional[list] = None
        phase_ids = {phase['id'] for phase in state.phases}
        live = {iid: item for iid, item in state.items.items() if item['state'] != 'cancelled'}
        for phase in state.phases:
            gate = []
            for kind, ident in state.gates.get(phase['id'], []):
                if kind == 'phase':
                    if ident not in phase_ids:
                        self.problems.append(f"phase {phase['key']} is gated on a removed phase")
                        continue
                    gate.append((('e', ident), 'gate'))
                else:
                    if ident not in live:
                        self.problems.append(f"phase {phase['key']} is gated on #{ident}, which is cancelled")
                        continue
                    gate.append((('i', ident), 'gate'))
            self.prereq[('s', phase['id'])] = gate
            self.prereq[('e', phase['id'])] = [(('i', item['id']), 'phase')
                                               for item in state.phase_items(phase['id'], cancelled=False)]
        for iid, item in live.items():
            if item['phase'] not in phase_ids:
                self.problems.append(f"#{iid} is in a removed phase")
                continue
            edges = []
            for on in state.deps.get(iid, []):
                if on not in live:
                    self.problems.append(f"#{iid} depends on #{on}, which is cancelled")
                    continue
                edges.append((('i', on), 'depends'))
            edges.append((('s', item['phase']), 'phase'))
            self.prereq[('i', iid)] = edges
        self.closing_waits: dict = {}
        for iid, item in live.items():
            if item['closing'] and ('i', iid) in self.prereq:
                waiting = self._waiting_for(('i', iid))
                others = [other['id'] for other in state.phase_items(item['phase'], cancelled=False)
                          if other['id'] != iid and ('i', other['id']) not in waiting]
                self.closing_waits[iid] = others
                self.prereq[('i', iid)] = self.prereq[('i', iid)] + [(('i', other), 'closing') for other in others]
        for phase in state.phases:
            closing = [item['id'] for item in state.phase_items(phase['id'], cancelled=False) if item['closing']]
            if len(closing) > 1:
                self.problems.append(f"phase {phase['key']} has {len(closing)} closing items")
        self.cycle = self._find_cycle()
        if self.cycle:
            self.problems.append(f"a cycle: {self.cycle_text()}")
        self.order = [] if self.problems else self._topo()
        self.finished: dict = {} if self.problems else self._finished()

    def _waiting_for(self, target: tuple) -> set:
        """Nodes that wait for ``target`` over dependencies, gates and phases (no closing edges)."""
        reverse: dict = {}
        for node, edges in self.prereq.items():
            for prereq, why in edges:
                if why != 'closing':
                    reverse.setdefault(prereq, []).append(node)
        seen, stack = set(), [target]
        while stack:
            for node in reverse.get(stack.pop(), []):
                if node not in seen:
                    seen.add(node)
                    stack.append(node)
        return seen

    def _find_cycle(self) -> Optional[list]:
        color: dict = {}
        for start in self.prereq:
            if color.get(start):
                continue
            stack = [(start, iter(self.prereq.get(start, [])))]
            path = [start]
            color[start] = 1
            while stack:
                node, edges = stack[-1]
                step = next(edges, None)
                if step is None:
                    color[node] = 2
                    stack.pop()
                    path.pop()
                    continue
                prereq, why = step
                if color.get(prereq) == 1:
                    loop = path[path.index(prereq):]
                    first = next((index for index, node in enumerate(loop) if node[0] == 'i'), 0)
                    loop = loop[first:] + loop[:first]          # it reads from an item, as the refusal names it
                    return loop + [loop[0]]
                if not color.get(prereq):
                    color[prereq] = 1
                    path.append(prereq)
                    stack.append((prereq, iter(self.prereq.get(prereq, []))))
        return None

    def edge_why(self, node: tuple, prereq: tuple) -> Optional[str]:
        return next((why for other, why in self.prereq.get(node, []) if other == prereq), None)

    def cycle_text(self) -> str:
        """``#57 teacher-ganon → phase stage1 starts → phase data finished → #61 tracks → #57 teacher-ganon``, a
        closing edge named (``#21 merged (closing: waits for its phase) → ...``)."""
        parts = []
        for index, node in enumerate(self.cycle or []):
            text = _node_text(self.state, node)
            if index + 1 < len(self.cycle) and self.edge_why(node, self.cycle[index + 1]) == 'closing':
                text += ' (closing: waits for its phase)'
            parts.append(text)
        return ' → '.join(parts)

    def _topo(self) -> list:
        """Every node, prerequisites before what waits for them."""
        seen, order = set(), []
        for start in self.prereq:
            if start in seen:
                continue
            seen.add(start)
            stack = [(start, iter(self.prereq.get(start, [])))]
            while stack:
                node, edges = stack[-1]
                step = next(edges, None)
                if step is None:
                    order.append(node)
                    stack.pop()
                    continue
                if step[0] not in seen:
                    seen.add(step[0])
                    stack.append((step[0], iter(self.prereq.get(step[0], []))))
        return order

    def _finished(self) -> dict:
        done: dict = {}
        for node in self.order:
            prereqs = all(done.get(prereq, False) for prereq, _ in self.prereq.get(node, []))
            kind, ident = node
            if kind == 'i':
                done[node] = self.state.items[ident]['state'] == 'done' and prereqs
            elif kind == 's':
                done[node] = prereqs
            else:
                done[node] = bool(self.state.phase_items(ident)) and prereqs
        return done

    def unfinished(self, node: tuple) -> list:
        return [prereq for prereq, _ in self.prereq.get(node, []) if not self.finished.get(prereq, False)]


def _finished_items(state: PlanState) -> tuple:
    graph = Graph(state)
    return graph, {node for node, value in graph.finished.items() if value and node[0] in 'ie'}


def _reach(state: PlanState, before: set, after_graph: Graph) -> list:
    """The items and phases a write un-finished (finished before, not after), earliest first."""
    lost = [node for node in after_graph.order if node in before and not after_graph.finished.get(node)]
    return lost


def reach_text(state: PlanState, lost: list) -> str:
    items = [node for node in lost if node[0] == 'i']
    phases = [state.phase(node[1])['key'] for node in lost if node[0] == 'e' and state.phase(node[1])]
    if not items and not phases:
        return ''
    if items:
        first = state.items[items[0][1]]
        text = f"this un-finishes {label(first)}"
        if len(items) > 1:
            text += f" and {len(items) - 1} item{'s' if len(items) > 2 else ''} after it"
    else:
        text = 'this un-finishes'
    if phases:
        text += f"{'; phase' if items else ' phase'}{'s' if len(phases) > 1 else ''} {', '.join(phases)}"
    return text


# ------------------------------------------------------------------------------------------------ writes

class _Write:
    """One write's transaction: what it read, the events it adds (written once the graph passed), the links it
    answers, and its output lines."""

    def __init__(self, con, plan: int, agent: str, allow_closed: bool = False):
        self.con, self.plan, self.agent, self.now = con, plan, agent, time.time()
        self.plan_row = dict(con.execute('SELECT * FROM plans WHERE id = ?', (plan,)).fetchone())
        if self.plan_row['status'] != 'active' and not allow_closed:
            raise PlanError(f"plan {self.plan_row['version']} is {self.plan_row['status']}: it refuses every write "
                            f"(`triforce plan reopen {self.plan_row['version']} --reason TEXT --agent NAME` first)")
        self.before = _read_state(con, plan)
        self.before_graph, self.before_finished = _finished_items(self.before)
        self.events: list = []
        self.answers: list = []
        self.lines: list = []
        self.result: dict = {'ok': True}

    def event(self, action: str, phase: Optional[int] = None, item: Optional[int] = None, **detail) -> int:
        self.events.append((action, phase, item, detail))
        return len(self.events) - 1

    def answer(self, link_id: int, event_index: int, note: str):
        self.answers.append((link_id, event_index, note))

    def say(self, line: str):
        self.lines.append(line)

    def finish(self) -> dict:
        after = _read_state(self.con, self.plan)
        graph = Graph(after)
        if graph.cycle:
            raise PlanError(f"refused: a cycle: {graph.cycle_text()}")
        other = [problem for problem in graph.problems if not problem.startswith('a cycle')]
        if other and not self.before_graph.problems:
            raise PlanError(f"refused: it would leave the record inconsistent: {'; '.join(other)}")
        lost = _reach(after, self.before_finished, graph)
        text = reach_text(after, lost)
        if text and self.events:
            self.say(text)
            action, phase, item, detail = self.events[0]
            self.events[0] = (action, phase, item, {**detail, 'unfinishes': [ref(node) for node in lost]})
        ids = [_insert_event(self.con, self.now, self.agent, self.plan, phase, item, action, detail)
               for action, phase, item, detail in self.events]
        for link_id, index, note in self.answers:
            self.con.execute('UPDATE links SET answered_ts = ?, answered_event = ?, answered_by = ?, answered_note = ? '
                             'WHERE id = ? AND answered_ts IS NULL', (self.now, ids[index], self.agent, note, link_id))
        self.result['message'] = '\n'.join(self.lines)
        if text:
            self.result['unfinishes'] = [ref(node) for node in lost]
        return self.result


def _insert_event(con, ts, actor, plan, phase, item, action, detail) -> int:
    return con.execute('INSERT INTO events (ts, actor, plan, phase, item, action, detail) VALUES (?, ?, ?, ?, ?, ?, ?)',
                       (ts, actor, plan, phase, item, action, json.dumps(detail, sort_keys=True))).lastrowid


def _write(con, plan: Optional[int], agent: str, change, allow_closed: bool = False, item_ref=None,
           plan_version: Optional[str] = None) -> dict:
    """Runs ``change(write)`` (or ``change(write, item_id)``) in one transaction."""
    _agent(agent)
    with q.transaction(con, PATIENCE, what=WHAT):
        if plan_version is not None:
            plan = plan_id(con, plan_version)
        if item_ref is not None:
            iid = item_id(con, item_ref, plan)
            plan = con.execute('SELECT plan FROM items WHERE id = ?', (iid,)).fetchone()[0]
            write = _Write(con, plan, agent, allow_closed)
            change(write, iid)
        else:
            plan = plan_id(con) if plan is None else plan
            write = _Write(con, plan, agent, allow_closed)
            change(write)
        return write.finish()


def _renumber_phases(con, plan: int, order: list):
    for position, phase in enumerate(order, 1):
        con.execute('UPDATE phases SET position = ? WHERE id = ?', (position, phase))


def _renumber_items(con, phase: int, order: list):
    for position, item in enumerate(order, 1):
        con.execute('UPDATE items SET position = ? WHERE id = ?', (position, item))


def _item(con, iid: int) -> dict:
    return dict(con.execute('SELECT * FROM items WHERE id = ?', (iid,)).fetchone())


def _phase_order(con, plan: int) -> list:
    return [row[0] for row in con.execute('SELECT id FROM phases WHERE plan = ? AND removed_ts IS NULL '
                                          'ORDER BY position, id', (plan,))]


def _item_order(con, phase: int) -> list:
    return [row[0] for row in con.execute('SELECT id FROM items WHERE phase = ? ORDER BY position, id', (phase,))]


# ---------------------------------------------------------------------------------------- plans

def default_doc(version: str) -> str:
    """The version line's document: ``docs/retrospectives/<MAJOR.MINOR.GEN>.md``."""
    return f"docs/retrospectives/{'.'.join(version.split('.')[:3])}.md"


def _names_held(con) -> dict:
    """Every name a plan holds or held: name -> plan id."""
    held = {row['version']: row['id'] for row in con.execute('SELECT id, version FROM plans')}
    for row in con.execute("SELECT plan, detail FROM events WHERE action = 'plan-rename'"):
        held.setdefault(json.loads(row['detail'])['old'], row['plan'])
    return held


def new_plan(con: sqlite3.Connection, version: str, agent: str, template: str = 'default', groups: Iterable[str] = (),
             doc: Optional[str] = None, title: Optional[str] = None, writer_root: Optional[Path] = None) -> dict:
    """A plan for ``version``: the template's eleven phases (``TEMPLATE``; one teacher and one read per group of
    ``groups``) or none (``template='none'``).  Records the writer's root when the database has none yet."""
    _agent(agent)
    if not VERSION_RULE.fullmatch(version or ''):
        raise PlanError(f"version {version!r}: four numbers, as 2.0.4.0")
    if template not in ('default', 'none'):
        raise PlanError(f"template {template!r}: default or none")
    groups = list(groups)
    with q.transaction(con, PATIENCE, what=WHAT):
        held = _names_held(con)
        if version in held:
            row = con.execute('SELECT * FROM plans WHERE id = ?', (held[version],)).fetchone()
            if row['version'] == version and row['created_by'] == agent:
                raise AlreadySo(f"plan {version} exists already, made by you at {_when(row['created_ts'])}")
            if row['version'] == version:
                raise PlanError(f"plan {version} exists already, made by {row['created_by']} at "
                                f"{_when(row['created_ts'])}")
            raise PlanError(f"{version} was a name of plan {row['version']}: choose another")
        if writer(con) is None and writer_root is not None:
            con.execute("INSERT INTO meta (key, value) VALUES ('writer', ?)", (str(Path(writer_root).resolve()),))
        now = time.time()
        plan = con.execute('INSERT INTO plans (version, title, doc, status, created_ts, created_by) VALUES '
                           "(?, ?, ?, 'active', ?, ?)",
                           (version, _title(title or version), doc or default_doc(version), now, agent)).lastrowid
        _insert_event(con, now, agent, plan, None, None, 'plan-new',
                      {'version': version, 'template': template, 'groups': groups})
        if template == 'default':
            _apply_template(con, plan, agent, groups, now)
        count = con.execute('SELECT count(*) FROM items WHERE plan = ?', (plan,)).fetchone()[0]
        phases = con.execute('SELECT count(*) FROM phases WHERE plan = ?', (plan,)).fetchone()[0]
        graph = Graph(_read_state(con, plan))
        if graph.problems:
            raise PlanError(f"the template is inconsistent: {'; '.join(graph.problems)}")
    return {'ok': True, 'plan': plan, 'version': version,
            'message': f"plan {version} made ({phases} phases, {count} items) by {agent}"}


def rename_plan(con: sqlite3.Connection, old: str, new: str, agent: str, doc: Optional[str] = None) -> dict:
    if not VERSION_RULE.fullmatch(new or ''):
        raise PlanError(f"version {new!r}: four numbers, as 2.1.0.0")

    def change(write):
        row = write.plan_row
        if row['version'] == new:
            raise AlreadySo(f"plan {new} is named so already")
        held = _names_held(write.con)
        if new in held and held[new] != write.plan:
            raise PlanError(f"{new} is (or was) the name of another plan: choose another")
        new_doc = doc or (default_doc(new) if row['doc'] == default_doc(row['version']) else row['doc'])
        write.con.execute('UPDATE plans SET version = ?, doc = ? WHERE id = ?', (new, new_doc, write.plan))
        write.event('plan-rename', old=row['version'], new=new, doc_before=row['doc'], doc=new_doc)
        write.say(f"plan {row['version']} renamed {new}")
        if new_doc != row['doc']:
            write.say(f"its document is {new_doc} now; {row['doc']} still holds the old exported block: remove it")
        write.result['plan'] = write.plan
    return _write(con, None, agent, change, allow_closed=True, plan_version=old)


def close_plan(con: sqlite3.Connection, version: str, agent: str, as_: str) -> dict:
    if as_ not in ('landed', 'abandoned'):
        raise PlanError("--as landed or abandoned")

    def change(write):
        status = write.plan_row['status']
        if status == as_:
            raise AlreadySo(f"plan {version} is {as_} already")
        if status != 'active':
            raise PlanError(f"plan {version} is {status}: reopen it first")
        write.con.execute('UPDATE plans SET status = ? WHERE id = ?', (as_, write.plan))
        write.event('plan-close', status=as_)
        write.say(f"plan {version} closed as {as_}")
    return _write(con, None, agent, change, allow_closed=True, plan_version=version)


def reopen_plan(con: sqlite3.Connection, version: str, agent: str, reason: str) -> dict:
    _reason(reason)

    def change(write):
        if write.plan_row['status'] == 'active':
            raise PlanError(f"plan {version} is active")
        write.con.execute("UPDATE plans SET status = 'active' WHERE id = ?", (write.plan,))
        write.event('plan-reopen', status_before=write.plan_row['status'], reason=reason)
        write.say(f"plan {version} reopened")
    return _write(con, None, agent, change, allow_closed=True, plan_version=version)


def _reason(text: Optional[str], what: str = 'a reason') -> str:
    if not text or not text.strip():
        raise PlanError(f"{what} is required (--reason TEXT)")
    return text.strip()


# ---------------------------------------------------------------------------------------- phases

def _gate_entries(con, plan: int, phases: Iterable[str], items: Iterable) -> list:
    entries = []
    for key in phases:
        entries.append(('phase', _phase_row(con, plan, key)['id']))
    for ref_ in items:
        iid = item_id(con, ref_, plan)
        if _item(con, iid)['state'] == 'cancelled':
            raise PlanError(f"#{iid} is cancelled: a gate can't wait for it")
        entries.append(('item', iid))
    return entries


def _gate_text(con, entry: tuple) -> str:
    kind, ident = entry
    if kind == 'phase':
        return f"phase {con.execute('SELECT key FROM phases WHERE id = ?', (ident,)).fetchone()[0]}"
    return label(_item(con, ident))


def _add_gate(write: _Write, phase: dict, entry: tuple):
    kind, ident = entry
    column = 'on_phase' if kind == 'phase' else 'on_item'
    write.con.execute(f'INSERT INTO gates (phase, {column}, created_ts, created_by) VALUES (?, ?, ?, ?)',
                      (phase['id'], ident, write.now, write.agent))
    if kind == 'phase':
        other = write.con.execute('SELECT key, position FROM phases WHERE id = ?', (ident,)).fetchone()
        mine = write.con.execute('SELECT position FROM phases WHERE id = ?', (phase['id'],)).fetchone()[0]
        if other['position'] > mine:
            write.say(f"warning: phase {phase['key']} is gated on phase {other['key']}, placed after it (the board "
                      f"draws it backwards)")


def _gates_of(con, phase: int) -> list:
    return [('phase', row['on_phase']) if row['on_phase'] is not None else ('item', row['on_item'])
            for row in con.execute('SELECT * FROM gates WHERE phase = ? ORDER BY rowid', (phase,))]


def _remove_gate(con, phase: int, entry: tuple):
    kind, ident = entry
    column = 'on_phase' if kind == 'phase' else 'on_item'
    con.execute(f'DELETE FROM gates WHERE phase = ? AND {column} = ?', (phase, ident))


def _place(order: list, moving: int, before: Optional[int], after: Optional[int]) -> list:
    order = [ident for ident in order if ident != moving]
    if before is not None:
        order.insert(order.index(before), moving)
    elif after is not None:
        order.insert(order.index(after) + 1, moving)
    else:
        order.append(moving)
    return order


def add_phase(con: sqlite3.Connection, plan: Optional[int], key: str, agent: str, title: str,
              on_phases: Iterable[str] = (), on_items: Iterable = (), no_gate: bool = False,
              before: Optional[str] = None, after: Optional[str] = None, description: str = '') -> dict:
    """A phase; its gate must be stated (``on_phases``, ``on_items`` or ``no_gate``)."""
    _phase_key(key)
    title = _title(title)
    on_phases, on_items = list(on_phases), list(on_items)
    if not (on_phases or on_items) and not no_gate:
        raise PlanError("state the new phase's gate: --on-phase P, --on-item ITEM, or --no-gate (an implicit "
                        "\"after the previous phase\" would be a gate nobody chose)")
    if (on_phases or on_items) and no_gate:
        raise PlanError("--no-gate with a gate")
    if before and after:
        raise PlanError("--before or --after, not both")

    def change(write):
        con_ = write.con
        existing = con_.execute('SELECT * FROM phases WHERE plan = ? AND key = ? AND removed_ts IS NULL',
                                (write.plan, key)).fetchone()
        if existing is not None:
            if existing['created_by'] == agent and existing['title'] == title:
                raise AlreadySo(f"phase {key} exists already, added by you")
            raise PlanError(f"phase {key} exists already ({existing['title']}, added by {existing['created_by']})")
        entries = _gate_entries(con_, write.plan, on_phases, on_items)
        anchor = _phase_row(con_, write.plan, before or after)['id'] if (before or after) else None
        phase_id = con_.execute('INSERT INTO phases (plan, key, title, description, position, created_ts, created_by) '
                                'VALUES (?, ?, ?, ?, 0, ?, ?)',
                                (write.plan, key, title, description or '', write.now, agent)).lastrowid
        _renumber_phases(con_, write.plan, _place(_phase_order(con_, write.plan), phase_id,
                                                  anchor if before else None, anchor if after else None))
        phase = dict(con_.execute('SELECT * FROM phases WHERE id = ?', (phase_id,)).fetchone())
        for entry in entries:
            _add_gate(write, phase, entry)
        write.event('phase-add', phase_id, key=key, title=title,
                    gate=[_gate_text(con_, entry) for entry in entries])
        position = con_.execute('SELECT position FROM phases WHERE id = ?', (phase_id,)).fetchone()[0]
        write.lines.insert(0, f"phase {key} added at {position}, gate: "
                              f"{', '.join(_gate_text(con_, entry) for entry in entries) or 'none'}")
        write.result['phase'] = key
    return _write(con, plan, agent, change)


def edit_phase(con: sqlite3.Connection, plan: Optional[int], key: str, agent: str, new_key: Optional[str] = None,
               title: Optional[str] = None, description: Optional[str] = None) -> dict:
    def change(write):
        phase = _phase_row(write.con, write.plan, key)
        fields = {}
        if new_key is not None and new_key != phase['key']:
            _phase_key(new_key)
            if write.con.execute('SELECT 1 FROM phases WHERE plan = ? AND key = ? AND removed_ts IS NULL',
                                 (write.plan, new_key)).fetchone():
                raise PlanError(f"phase {new_key} exists already")
            fields['key'] = new_key
        if title is not None and _title(title) != phase['title']:
            fields['title'] = _title(title)
        if description is not None and description != phase['description']:
            fields['description'] = description
        if not fields:
            raise AlreadySo(f"phase {key} is so already")
        write.con.execute(f"UPDATE phases SET {', '.join(f'{name} = ?' for name in fields)} WHERE id = ?",
                          (*fields.values(), phase['id']))
        write.event('phase-edit', phase['id'], before={name: phase[name] for name in fields}, after=fields)
        write.say(f"phase {key} edited: {', '.join(fields)}")
    return _write(con, plan, agent, change)


def move_phase(con: sqlite3.Connection, plan: Optional[int], key: str, agent: str, before: Optional[str] = None,
               after: Optional[str] = None) -> dict:
    if bool(before) == bool(after):
        raise PlanError("--before P or --after P")

    def change(write):
        phase = _phase_row(write.con, write.plan, key)
        anchor = _phase_row(write.con, write.plan, before or after)['id']
        old = _phase_order(write.con, write.plan)
        new = _place(old, phase['id'], anchor if before else None, anchor if after else None)
        if new == old:
            raise AlreadySo(f"phase {key} is there already")
        _renumber_phases(write.con, write.plan, new)
        write.event('phase-move', phase['id'], position_before=old.index(phase['id']) + 1,
                    position=new.index(phase['id']) + 1)
        write.say(f"phase {key} moved to {new.index(phase['id']) + 1}")
        for entry in _gates_of(write.con, phase['id']):
            if entry[0] == 'phase' and new.index(entry[1]) > new.index(phase['id']):
                write.say(f"warning: phase {key} is gated on {_gate_text(write.con, entry)}, placed after it")
    return _write(con, plan, agent, change)


def gate_phase(con: sqlite3.Connection, plan: Optional[int], key: str, agent: str, add_phases: Iterable[str] = (),
               add_items: Iterable = (), remove_phases: Iterable[str] = (), remove_items: Iterable = ()) -> dict:
    def change(write):
        phase = _phase_row(write.con, write.plan, key)
        have = _gates_of(write.con, phase['id'])
        added, removed = [], []
        for entry in _gate_entries(write.con, write.plan, add_phases, add_items):
            if entry not in have and entry not in added:
                added.append(entry)
        for kind, refs in (('phase', remove_phases), ('item', remove_items)):
            for ref_ in refs:
                entry = (('phase', _phase_row(write.con, write.plan, ref_)['id']) if kind == 'phase'
                         else ('item', item_id(write.con, ref_, write.plan)))
                if entry not in have:
                    raise PlanError(f"phase {key}'s gate has no {_gate_text(write.con, entry)}")
                removed.append(entry)
        if not added and not removed:
            raise AlreadySo(f"phase {key}'s gate is so already")
        for entry in removed:
            _remove_gate(write.con, phase['id'], entry)
        for entry in added:
            _add_gate(write, phase, entry)
        write.event('phase-gate', phase['id'], added=[_gate_text(write.con, entry) for entry in added],
                    removed=[_gate_text(write.con, entry) for entry in removed])
        gate = _gates_of(write.con, phase['id'])
        write.lines.insert(0, f"phase {key}'s gate: {', '.join(_gate_text(write.con, entry) for entry in gate) or 'none'}")
    return _write(con, plan, agent, change)


def remove_phase(con: sqlite3.Connection, plan: Optional[int], key: str, agent: str, reason: str,
                 move_items_to: Optional[str] = None, regate: bool = False,
                 regate_to_phase: Optional[str] = None) -> dict:
    """Hides a phase (``removed_ts``).  Refused with items unless ``move_items_to``; refused while other phases are
    gated on it unless ``regate``: each such gate then waits for the removed phase's own gate and for each item it
    held (or for phase ``regate_to_phase``)."""
    _reason(reason)
    if regate_to_phase and not regate:
        raise PlanError("--regate-to-phase needs --regate")

    def change(write):
        con_ = write.con
        phase = _phase_row(con_, write.plan, key)
        items = _item_order(con_, phase['id'])
        dependents = [row['phase'] for row in con_.execute(
            'SELECT gates.phase FROM gates JOIN phases ON phases.id = gates.phase WHERE on_phase = ? '
            'AND phases.removed_ts IS NULL', (phase['id'],))]
        if items and not move_items_to:
            raise PlanError(f"phase {key} has {len(items)} items: --move-items-to P moves them first")
        if dependents and not regate:
            names = [con_.execute('SELECT key FROM phases WHERE id = ?', (ident,)).fetchone()[0] for ident in dependents]
            raise PlanError(f"phases {', '.join(names)} are gated on phase {key}: --regate gives them its own gate and "
                            f"its items instead (or --regate --regate-to-phase P)")
        target = None
        if move_items_to:
            target = _phase_row(con_, write.plan, move_items_to)
            if target['id'] == phase['id']:
                raise PlanError("--move-items-to another phase")
            order = _item_order(con_, target['id']) + items
            con_.execute(f"UPDATE items SET phase = ? WHERE id IN ({','.join('?' * len(items))})",
                         (target['id'], *items))
            _renumber_items(con_, target['id'], order)
            closing = [row[0] for row in con_.execute("SELECT id FROM items WHERE phase = ? AND closing = 1 AND "
                                                      "state != 'cancelled'", (target['id'],))]
            if len(closing) > 1:
                raise PlanError(f"phase {target['key']} would have two closing items ({', '.join(f'#{c}' for c in closing)}): "
                                f"`edit ITEM --not-closing` one first")
            write.say(f"{len(items)} items moved to phase {target['key']}")
        own_gate = _gates_of(con_, phase['id'])
        regated = {}
        for dependent in dependents:
            _remove_gate(con_, dependent, ('phase', phase['id']))
            have = _gates_of(con_, dependent)
            if regate_to_phase:
                new = [('phase', _phase_row(con_, write.plan, regate_to_phase)['id'])]
            else:
                new = list(own_gate) + [('item', iid) for iid in items
                                        if _item(con_, iid)['state'] != 'cancelled']
            row = dict(con_.execute('SELECT * FROM phases WHERE id = ?', (dependent,)).fetchone())
            for entry in new:
                if entry not in have and entry != ('phase', phase['id']):
                    _add_gate(write, row, entry)
                    have.append(entry)
            regated[row['key']] = [_gate_text(con_, entry) for entry in new]
            write.say(f"phase {row['key']} now waits for: {', '.join(regated[row['key']]) or 'nothing'}")
        con_.execute('DELETE FROM gates WHERE phase = ?', (phase['id'],))
        con_.execute('UPDATE phases SET removed_ts = ? WHERE id = ?', (write.now, phase['id']))
        _renumber_phases(con_, write.plan, _phase_order(con_, write.plan))
        write.event('phase-remove', phase['id'], key=key, reason=reason, moved_to=target and target['key'],
                    items=items, regated=regated, gate=[_gate_text(con_, entry) for entry in own_gate])
        write.lines.insert(0, f"phase {key} removed")
    return _write(con, plan, agent, change)


# ---------------------------------------------------------------------------------------- items

def _closing_conflict(con, phase: int, iid: int) -> Optional[int]:
    row = con.execute("SELECT id FROM items WHERE phase = ? AND closing = 1 AND state != 'cancelled' AND id != ?",
                      (phase, iid)).fetchone()
    return None if row is None else row[0]


def _phase_entry_check(write: _Write, phase: dict, iid: int, after: list, anyway: Optional[str], verb: str):
    """Refuses bringing an item into a phase that is done and gated on, or whose closing item is done, unless it
    comes after the closing item (``after``) or ``anyway`` (docs/run-plan.md §2: a write that un-finishes)."""
    state, graph = write.before, write.before_graph
    if graph.problems:
        return
    closing = next((item for item in state.phase_items(phase['id'], cancelled=False)
                    if item['closing'] and item['id'] != iid), None)
    gated_on = any(('phase', phase['id']) in entries for pid, entries in state.gates.items())
    phase_done = graph.finished.get(('e', phase['id']), False)
    closing_done = closing is not None and closing['state'] == 'done'
    after_closing = closing is not None and closing['id'] in after
    if anyway:
        return
    if phase_done and gated_on:
        raise PlanError(f"phase {phase['key']} is done and other work waits for it: {verb} un-finishes it "
                        f"(--anyway REASON if it really is unfinished again)")
    if closing_done and not after_closing:
        raise PlanError(f"phase {phase['key']}'s closing item {label(closing)} is done: {verb} with --after "
                        f"{closing['key'] or closing['id']} (late work after it, outside its wait), or --anyway REASON "
                        f"(the phase really is unfinished again)")


def add_item(con: sqlite3.Connection, plan: Optional[int], phase: str, title: str, agent: str,
             key: Optional[str] = None, owner: Optional[str] = None, description: str = '', estimate=None,
             after: Iterable = (), closing: bool = False, manual: bool = False, anyway: Optional[str] = None) -> dict:
    title = _title(title)
    _item_key(key)
    estimate = _estimate(estimate)
    after = list(after)

    def change(write):
        con_ = write.con
        row = _phase_row(con_, write.plan, phase)
        if key is not None:
            other = con_.execute('SELECT * FROM items WHERE plan = ? AND key = ?', (write.plan, key)).fetchone()
            if other is not None:
                if other['created_by'] == agent and other['title'] == title and other['phase'] == row['id']:
                    raise AlreadySo(f"#{other['id']} {key} exists already, added by you")
                raise PlanError(f"key {key} is #{other['id']}'s ({other['title']}, added by {other['created_by']})")
        afters = [item_id(con_, ref_, write.plan) for ref_ in after]
        for on in afters:
            if _item(con_, on)['state'] == 'cancelled':
                raise PlanError(f"#{on} is cancelled: nothing may depend on it")
        if closing:
            other = con_.execute("SELECT id FROM items WHERE phase = ? AND closing = 1 AND state != 'cancelled'",
                                 (row['id'],)).fetchone()
            if other is not None:
                raise PlanError(f"phase {phase} has a closing item already (#{other[0]}): one a phase")
        _phase_entry_check(write, row, -1, afters, anyway, 'adding to it')
        iid = con_.execute('INSERT INTO items (plan, phase, key, title, description, owner, state, estimate, closing, '
                           'manual, position, created_ts, created_by, anyway) '
                           "VALUES (?, ?, ?, ?, ?, ?, 'todo', ?, ?, ?, ?, ?, ?, ?)",
                           (write.plan, row['id'], key, title, description or '', owner, estimate, int(closing),
                            int(manual), len(_item_order(con_, row['id'])) + 1, write.now, agent, anyway)).lastrowid
        for on in dict.fromkeys(afters):
            con_.execute('INSERT INTO deps (item, on_item, created_ts, created_by) VALUES (?, ?, ?, ?)',
                         (iid, on, write.now, agent))
        write.event('add', row['id'], iid, title=title, key=key, owner=owner, estimate=estimate, after=afters,
                    closing=closing, manual=manual, anyway=anyway)
        write.lines.insert(0, f"#{iid} added to {phase}: {title}" + (f" (after {', '.join(f'#{a}' for a in afters)})"
                                                                     if afters else ''))
        write.result['item'] = iid
    return _write(con, plan, agent, change)


def edit_item(con: sqlite3.Connection, item, agent: str, plan: Optional[int] = None, title: Optional[str] = None,
              description: Optional[str] = None, key=UNSET, owner=UNSET, estimate=UNSET,
              closing: Optional[bool] = None) -> dict:
    def change(write, iid):
        row = _item(write.con, iid)
        fields = {}
        if title is not None and _title(title) != row['title']:
            fields['title'] = _title(title)
        if description is not None and description != row['description']:
            fields['description'] = description
        if key is not UNSET and key != row['key']:
            _item_key(key)
            if key is not None and write.con.execute('SELECT 1 FROM items WHERE plan = ? AND key = ?',
                                                     (write.plan, key)).fetchone():
                raise PlanError(f"key {key} is taken")
            fields['key'] = key
        if owner is not UNSET and owner != row['owner']:
            fields['owner'] = owner
        if estimate is not UNSET:
            value = _estimate(estimate)
            if value != row['estimate']:
                fields['estimate'] = value
        if closing is not None and int(closing) != row['closing']:
            if closing and row['state'] != 'cancelled':
                other = _closing_conflict(write.con, row['phase'], iid)
                if other is not None:
                    raise PlanError(f"its phase has a closing item already (#{other}): one a phase")
            fields['closing'] = int(closing)
        if not fields:
            raise AlreadySo(f"#{iid} is so already")
        if row['state'] == 'cancelled' and fields != {'closing': 0}:
            raise PlanError(f"#{iid} is cancelled: only `note` and `--not-closing` (or reopen-item first)")
        write.con.execute(f"UPDATE items SET {', '.join(f'{name} = ?' for name in fields)} WHERE id = ?",
                          (*fields.values(), iid))
        write.event('edit', row['phase'], iid, before={name: row[name] for name in fields}, after=fields)
        write.lines.insert(0, f"#{iid} edited: {', '.join(fields)}")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def move_item(con: sqlite3.Connection, item, agent: str, phase: str, plan: Optional[int] = None,
              before=None, after: Iterable = (), anyway: Optional[str] = None) -> dict:
    """Moves an item to ``phase`` (before item ``before``, else last).  Checked like a new edge (the cycle), for a
    second closing item, and like ``add`` for a done phase (``after``: items it now depends on, as ``add --after``)."""
    after = list(after)

    def change(write, iid):
        con_ = write.con
        row = _item(con_, iid)
        target = _phase_row(con_, write.plan, phase)
        anchor = item_id(con_, before, write.plan) if before is not None else None
        if anchor is not None and _item(con_, anchor)['phase'] != target['id']:
            raise PlanError(f"#{anchor} is not in phase {phase}")
        afters = [item_id(con_, ref_, write.plan) for ref_ in after]
        if row['closing'] and row['state'] != 'cancelled' and target['id'] != row['phase']:
            other = _closing_conflict(con_, target['id'], iid)
            if other is not None:
                raise PlanError(f"phase {phase} has a closing item already (#{other}): one a phase")
        if target['id'] != row['phase'] and row['state'] != 'cancelled':
            _phase_entry_check(write, target, iid, afters, anyway, 'moving into it')
        order = _item_order(con_, target['id'])
        new = _place(order, iid, anchor, None)
        if target['id'] == row['phase'] and new == order and not afters:
            raise AlreadySo(f"#{iid} is there already")
        con_.execute('UPDATE items SET phase = ? WHERE id = ?', (target['id'], iid))
        _renumber_items(con_, target['id'], new)
        if target['id'] != row['phase']:
            _renumber_items(con_, row['phase'], _item_order(con_, row['phase']))
        for on in afters:
            con_.execute('INSERT OR IGNORE INTO deps (item, on_item, created_ts, created_by) VALUES (?, ?, ?, ?)',
                         (iid, on, write.now, agent))
        if anyway:
            con_.execute('UPDATE items SET anyway = ? WHERE id = ?', (anyway, iid))
        old_key = con_.execute('SELECT key FROM phases WHERE id = ?', (row['phase'],)).fetchone()[0]
        write.event('move', target['id'], iid, phase_before=old_key, phase_after=phase, position=new.index(iid) + 1,
                    after=afters, anyway=anyway)
        write.lines.insert(0, f"#{iid} moved to {phase} at {new.index(iid) + 1}")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def _owner_check(row: dict, agent: str, for_: Optional[str], verb: str):
    owner = row['owner']
    if owner is None or owner == agent:
        if for_ is not None and for_ != owner:
            raise PlanError(f"--for {for_}: #{row['id']}'s owner is {owner or 'nobody'}")
        return
    if for_ != owner:
        raise PlanError(f"#{row['id']} is owned by {owner}: {verb} it only on the lead's word, with --for {owner}"
                        + (f" (--for {for_} names someone else)" if for_ else ''))


def _job_status(link: dict, rows: Optional[dict]) -> str:
    """A job link's status from the queue's ``rows``: the row's, or 'unreadable', 'vanished', 'replaced'."""
    if rows is None:
        return 'unreadable'
    row = rows.get(int(link['value']))
    if row is None:
        return 'vanished'
    if row.get('name') != link['job_name'] or abs((row.get('queued_ts') or 0) - (link['job_queued_ts'] or 0)) > 1e-3:
        return 'replaced'
    return row.get('status') or '?'


def _current_jobs(item: dict, links: list) -> list:
    """The item's job links since its current start, not removed."""
    start = item['started_ts']
    return [link for link in links if link['kind'] == 'job' and link['removed_ts'] is None
            and start is not None and link['ts'] >= start]


def _live_jobs(con, iid: int, rows: Optional[dict]) -> list:
    links = _rows(con, "SELECT * FROM links WHERE item = ? AND kind = 'job' AND removed_ts IS NULL", (iid,))
    return [link for link in links if _job_status(link, rows) in q.LIVE]


def _answer_failures(write: _Write, iid: int, rows: Optional[dict], index: int, why: str):
    row = _item(write.con, iid)
    links = _rows(write.con, 'SELECT * FROM links WHERE item = ? AND answered_ts IS NULL', (iid,))
    for link in _current_jobs(row, links):
        status = _job_status(link, rows)
        if status in FAILED:
            write.answer(link['id'], index, why)
            write.say(f"job #{link['value']} ({status}) answered by this {why}")


def _refuse_live(write: _Write, iid: int, rows: Optional[dict], anyway: Optional[str], verb: str):
    links = _rows(write.con, "SELECT * FROM links WHERE item = ? AND kind = 'job' AND removed_ts IS NULL", (iid,))
    if not links or anyway:
        return
    if rows is None:
        raise PlanError(f"the queue can't be read: can't tell whether #{iid}'s jobs still run "
                        f"(try again, or --anyway REASON to {verb} anyway)")
    live = [link for link in links if _job_status(link, rows) in q.LIVE]
    if live:
        raise PlanError(f"#{iid} has {', '.join(f'job #{link['value']} ({_job_status(link, rows)})' for link in live)}: "
                        f"stop it first, or --anyway REASON (the job is not stopped; stop it yourself)")


def _unfinished_prereqs(write: _Write, iid: int) -> list:
    graph = write.before_graph
    if graph.problems:
        return []
    return [node for node in graph.unfinished(('i', iid))]


def _prereq_names(write: _Write, nodes: list) -> str:
    return ', '.join(_node_text(write.before, node).replace(' starts', '') for node in nodes)


def _link_job(write: _Write, iid: int, job: int, rows: Optional[dict], answers: Iterable[int] = ()) -> int:
    con_ = write.con
    if rows is None:
        raise PlanError(f"the queue can't be read: job #{job} can't be checked; try again")
    row = rows.get(job)
    if row is None:
        raise PlanError(f"job #{job} is not in the queue")
    existing = con_.execute("SELECT * FROM links WHERE item = ? AND kind = 'job' AND value = ? AND removed_ts IS NULL",
                            (iid, str(job))).fetchone()
    if existing is not None:
        if existing['by'] == write.agent:
            raise AlreadySo(f"job #{job} is linked to #{iid} already, by you")
        raise PlanError(f"job #{job} is linked to #{iid} already, by {existing['by']} at {_when(existing['ts'])}")
    elsewhere = [other[0] for other in con_.execute(
        "SELECT item FROM links WHERE kind = 'job' AND value = ? AND removed_ts IS NULL AND item != ?",
        (str(job), iid))]
    item = _item(con_, iid)
    links = _rows(con_, 'SELECT * FROM links WHERE item = ? AND answered_ts IS NULL', (iid,))
    unanswered = [link for link in _current_jobs(item, links)
                  if _job_status(link, rows) in FAILED and int(link['value']) not in answers]
    link_id = con_.execute('INSERT INTO links (item, kind, value, job_name, job_queued_ts, ts, by) '
                           "VALUES (?, 'job', ?, ?, ?, ?, ?)",
                           (iid, str(job), row.get('name'), row.get('queued_ts'), write.now, write.agent)).lastrowid
    write.say(f"job #{job} linked ({row.get('name')}, {row.get('status')})")
    for other in elsewhere:
        write.say(f"note: job #{job} is linked to #{other} too")
    for link in unanswered:
        write.say(f"warning: job #{link['value']} {_job_status(link, rows)} and is still unanswered "
                  f"(`triforce plan ack {iid} --job {link['value']} --note TEXT --agent NAME`, or link the relaunch "
                  f"with --answers {link['value']})")
    return link_id


def _check_answers(con, iid: int, answers: Iterable[int], rows: Optional[dict]) -> list:
    """The unanswered job links of ``iid`` that ``answers`` names; ``PlanError`` for a job not linked to it, answered
    already, or one that has not failed."""
    out = []
    for job in answers:
        link = con.execute("SELECT * FROM links WHERE item = ? AND kind = 'job' AND value = ? AND removed_ts IS NULL",
                           (iid, str(job))).fetchone()
        if link is None:
            raise PlanError(f"--answers {job}: job #{job} is not linked to #{iid}")
        if link['answered_ts'] is not None:
            raise PlanError(f"--answers {job}: job #{job} was answered already by {link['answered_by']}")
        status = _job_status(dict(link), rows)
        if status not in FAILED and status != 'unreadable':
            raise PlanError(f"--answers {job}: job #{job} has not failed ({status})")
        out.append(dict(link))
    return out


def start(con: sqlite3.Connection, item, agent: str, plan: Optional[int] = None, owner: Optional[str] = None,
          for_: Optional[str] = None, job: Optional[int] = None, jobs: Optional[dict] = None,
          anyway: Optional[str] = None) -> dict:
    """todo -> doing (``started_ts``); ``owner`` hands it over; ``job`` links that job in the same step."""
    def change(write, iid):
        row = _item(write.con, iid)
        if row['state'] == 'doing':
            if row['started_by'] == agent and (owner is None or owner == row['owner']):
                extra = (f"; job #{job} was NOT linked: run `triforce plan link {iid} --job {job} --agent {agent}`"
                         if job is not None else '')
                raise AlreadySo(f"#{iid} was started by you at {_when(row['started_ts'])}{extra}")
            if row['started_by'] != agent:
                raise PlanError(f"#{iid} was started by {row['started_by']} at {_when(row['started_ts'])}, not by you")
        if row['state'] in ('done', 'cancelled'):
            raise PlanError(f"#{iid} is {row['state']}: `triforce plan reopen-item {iid} --reason TEXT` first")
        _owner_check(row, agent, for_, 'start')
        if row['state'] == 'doing':          # the starter handing it over: owner changes only
            write.con.execute('UPDATE items SET owner = ? WHERE id = ?', (owner, iid))
            write.event('start', row['phase'], iid, owner_before=row['owner'], owner=owner, handover=True)
            write.lines.insert(0, f"#{iid} handed over to {owner} by {agent}")
            write.result['item'] = iid
            return
        if row['hold']:
            raise PlanError(f"#{iid} is held ({row['hold']}, by {row['hold_by']}): `triforce plan unblock {iid}` first")
        waits = _unfinished_prereqs(write, iid)
        if waits and not anyway:
            raise PlanError(f"#{iid} waits for {_prereq_names(write, waits)}: --anyway REASON to start it before them")
        new_owner = owner or row['owner'] or agent
        write.con.execute("UPDATE items SET state = 'doing', started_ts = ?, started_by = ?, owner = ?, "
                          "anyway = COALESCE(?, anyway) WHERE id = ?",
                          (write.now, agent, new_owner, anyway if waits else None, iid))
        write.lines.insert(0, f"#{iid} started by {agent}; owner {new_owner}")
        detail = {'owner_before': row['owner'], 'owner': new_owner, 'for': for_}
        if waits:
            detail.update(anyway=anyway, waits=[ref(node) for node in waits])
        if job is not None:
            _link_job(write, iid, job, jobs)
            detail['job'] = job
        write.event('start', row['phase'], iid, **detail)
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def stop(con: sqlite3.Connection, item, agent: str, reason: str, plan: Optional[int] = None,
         for_: Optional[str] = None, anyway: Optional[str] = None, jobs: Optional[dict] = None) -> dict:
    """doing -> todo: ``started_ts`` cleared, links kept as history, unanswered failures answered."""
    _reason(reason)

    def change(write, iid):
        row = _item(write.con, iid)
        if row['state'] != 'doing':
            last = write.con.execute('SELECT * FROM events WHERE item = ? ORDER BY id DESC LIMIT 1', (iid,)).fetchone()
            if (row['state'] == 'todo' and last is not None and last['action'] == 'stop' and last['actor'] == agent
                    and json.loads(last['detail']).get('reason') == reason):
                raise AlreadySo(f"#{iid} was stopped by you already")
            raise PlanError(f"#{iid} is {row['state']}, not in progress")
        _owner_check(row, agent, for_, 'stop')
        _refuse_live(write, iid, jobs, anyway, 'stop it')
        index = write.event('stop', row['phase'], iid, reason=reason, anyway=anyway, **{'for': for_})
        _answer_failures(write, iid, jobs, index, 'stop')
        write.con.execute("UPDATE items SET state = 'todo', started_ts = NULL, started_by = NULL WHERE id = ?", (iid,))
        write.lines.insert(0, f"#{iid} stopped by {agent}: back to todo")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def done(con: sqlite3.Connection, item, agent: str, note: str, plan: Optional[int] = None, for_: Optional[str] = None,
         unstarted: bool = False, anyway: Optional[str] = None, jobs: Optional[dict] = None) -> dict:
    """doing -> done with ``note``; ``unstarted``: todo -> done in one call (a start and a done event)."""
    note = _reason(note, 'a note (--note TEXT: what came of it)')

    def change(write, iid):
        row = _item(write.con, iid)
        if row['state'] == 'done':
            if row['ended_by'] == agent and row['done_note'] == note:
                raise AlreadySo(f"#{iid} is done already, by you, with that note")
            who = 'you' if row['ended_by'] == agent else row['ended_by']
            raise PlanError(f"#{iid} is done already (by {who}, {_when(row['ended_ts'])}) with another note: add yours "
                            f"with `triforce plan note {iid} TEXT`")
        if row['state'] == 'cancelled':
            raise PlanError(f"#{iid} is cancelled: reopen-item first")
        if row['state'] == 'todo' and not unstarted:
            raise PlanError(f"#{iid} is not started: `triforce plan start {iid}` first, or `done --unstarted` for a "
                            f"checklist item with no work to watch")
        _owner_check(row, agent, for_, 'finish')
        if row['hold']:
            raise PlanError(f"#{iid} is held ({row['hold']}): unblock it first")
        _refuse_live(write, iid, jobs, anyway, 'finish it')
        waits = _unfinished_prereqs(write, iid)
        if waits and not anyway:
            raise PlanError(f"#{iid} waits for {_prereq_names(write, waits)}: --anyway REASON to finish it before them")
        if row['state'] == 'todo':
            write.event('start', row['phase'], iid, owner=row['owner'] or agent, unstarted=True)
            write.con.execute("UPDATE items SET started_ts = ?, started_by = ?, owner = COALESCE(owner, ?) WHERE id = ?",
                              (write.now, agent, agent, iid))
        index = write.event('done', row['phase'], iid, note=note, anyway=anyway if waits else None,
                            **{'for': for_})
        _answer_failures(write, iid, jobs, index, 'done')
        write.con.execute("UPDATE items SET state = 'done', ended_ts = ?, ended_by = ?, done_note = ?, "
                          "anyway = COALESCE(?, anyway) WHERE id = ?",
                          (write.now, agent, note, anyway if waits else None, iid))
        write.lines.insert(0, f"#{iid} done by {agent}: {note}")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def auto_done(item: dict, links: list, rows: Optional[dict]) -> Optional[list]:
    """The jobs that check ``item`` off (docs/run-plan.md §3), None when they don't: in progress, not manual, no
    hold, every job linked since its start ended, at least one completed with exit 0, every other one answered."""
    if item['state'] != 'doing' or item['manual'] or item['hold'] or rows is None:
        return None
    current = _current_jobs(item, links)
    completed = []
    for link in current:
        status = _job_status(link, rows)
        if status == 'completed' and (rows[int(link['value'])].get('exit_code') or 0) == 0:
            completed.append(int(link['value']))
        elif status in FAILED and link['answered_ts'] is not None:
            continue
        else:
            return None
    return completed or None


def settle(con: sqlite3.Connection, agent: str, rows: Optional[dict], plan: Optional[int] = None,
           job: Optional[int] = None) -> dict:
    """Stores as done every item of the active plans (or ``plan``; or those linking ``job``) that its jobs checked
    off (``auto_done``), one ``done`` event each (``auto``); nothing when the queue could not be read."""
    _agent(agent)
    if rows is None:
        return {'ok': True, 'items': [], 'message': "the queue can't be read: nothing settled"}
    settled = []
    with q.transaction(con, PATIENCE, what=WHAT):
        plans = ([plan] if plan is not None else
                 [row[0] for row in con.execute("SELECT id FROM plans WHERE status = 'active'")])
        for pid in plans:
            state = _read_state(con, pid)
            for iid, item in state.items.items():
                links = state.links.get(iid, [])
                if job is not None and str(job) not in {link['value'] for link in links if link['kind'] == 'job'}:
                    continue
                completed = auto_done(item, links, rows)
                if completed is None:
                    continue
                note = ', '.join(f"job #{number}" for number in completed) + ' completed'
                con.execute("UPDATE items SET state = 'done', ended_ts = ?, ended_by = ?, done_note = ? WHERE id = ?",
                            (time.time(), agent, note, iid))
                _insert_event(con, time.time(), agent, pid, item['phase'], iid, 'done',
                              {'note': note, 'auto': True, 'jobs': completed})
                settled.append(iid)
    return {'ok': True, 'items': settled,
            'message': '\n'.join(f"#{iid} done: its jobs completed" for iid in settled) or 'nothing to settle'}


def _dependents(con, iid: int) -> tuple:
    deps = [row[0] for row in con.execute('SELECT item FROM deps JOIN items ON items.id = deps.item WHERE on_item = ? '
                                          "AND items.state != 'cancelled'", (iid,))]
    gates = [row[0] for row in con.execute('SELECT gates.phase FROM gates JOIN phases ON phases.id = gates.phase '
                                           'WHERE on_item = ? AND phases.removed_ts IS NULL', (iid,))]
    return deps, gates


def cancel(con: sqlite3.Connection, item, agent: str, reason: str, plan: Optional[int] = None,
           for_: Optional[str] = None, release: bool = False, replace_with=None, anyway: Optional[str] = None,
           jobs: Optional[dict] = None) -> dict:
    """todo or doing -> cancelled.  Refused while others depend on it (or a phase is gated on it) unless ``release``
    (those waits removed) or ``replace_with`` (they wait for that item instead)."""
    _reason(reason)
    if release and replace_with is not None:
        raise PlanError("--release or --replace-with, not both")

    def change(write, iid):
        con_ = write.con
        row = _item(con_, iid)
        if row['state'] == 'cancelled':
            if row['cancel_reason'] == reason and row['ended_by'] == agent:
                raise AlreadySo(f"#{iid} is cancelled already, by you, for that reason")
            raise PlanError(f"#{iid} is cancelled already (by {row['ended_by']}: {row['cancel_reason']})")
        if row['state'] == 'done':
            raise PlanError(f"#{iid} is done: reopen-item first")
        _owner_check(row, agent, for_, 'cancel')
        if row['state'] == 'doing':
            _refuse_live(write, iid, jobs, anyway, 'cancel it')
        deps, gates = _dependents(con_, iid)
        index = write.event('cancel', row['phase'], iid, reason=reason, anyway=anyway, **{'for': for_})
        if deps or gates:
            names = [label(_item(con_, dep)) for dep in deps] + [
                f"phase {con_.execute('SELECT key FROM phases WHERE id = ?', (gate,)).fetchone()[0]}" for gate in gates]
            if not release and replace_with is None:
                raise PlanError(f"{', '.join(names)} wait for #{iid}: --release (nothing waits for it any more) or "
                                f"--replace-with ITEM (they wait for that instead)")
            new = item_id(con_, replace_with, write.plan) if replace_with is not None else None
            if new is not None:
                if new == iid:
                    raise PlanError("--replace-with another item")
                if _item(con_, new)['state'] == 'cancelled':
                    raise PlanError(f"#{new} is cancelled")
            for dep in deps:
                con_.execute('DELETE FROM deps WHERE item = ? AND on_item = ?', (dep, iid))
                if new is not None and dep != new:
                    con_.execute('INSERT OR IGNORE INTO deps (item, on_item, created_ts, created_by) VALUES (?, ?, ?, ?)',
                                 (dep, new, write.now, agent))
                write.event('replace' if new else 'release', None, dep, on=iid, replaced_by=new)
            for gate in gates:
                _remove_gate(con_, gate, ('item', iid))
                if new is not None and ('item', new) not in _gates_of(con_, gate):
                    con_.execute('INSERT INTO gates (phase, on_item, created_ts, created_by) VALUES (?, ?, ?, ?)',
                                 (gate, new, write.now, agent))
                write.event('replace' if new else 'release', gate, None, on=iid, replaced_by=new)
            write.say(f"{', '.join(names)} " + (f"now wait for #{new}" if new else "no longer wait for it"))
        _answer_failures(write, iid, jobs, index, 'cancel')
        con_.execute("UPDATE items SET state = 'cancelled', ended_ts = ?, ended_by = ?, cancel_reason = ? WHERE id = ?",
                     (write.now, agent, reason, iid))
        write.lines.insert(0, f"#{iid} cancelled by {agent}: {reason}")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def reopen_item(con: sqlite3.Connection, item, agent: str, reason: str, plan: Optional[int] = None,
                jobs: Optional[dict] = None) -> dict:
    """done or cancelled -> todo; the done items that rested on the old result are named."""
    _reason(reason)

    def change(write, iid):
        con_ = write.con
        row = _item(con_, iid)
        if row['state'] == 'doing':
            raise PlanError(f"#{iid} is in progress: `triforce plan stop {iid} --reason TEXT` instead")
        if row['state'] == 'todo':
            last = con_.execute('SELECT * FROM events WHERE item = ? ORDER BY id DESC LIMIT 1', (iid,)).fetchone()
            if (last is not None and last['action'] == 'reopen-item' and last['actor'] == agent
                    and json.loads(last['detail']).get('reason') == reason):
                raise AlreadySo(f"#{iid} was reopened by you already")
            raise PlanError(f"#{iid} is todo already")
        if row['state'] == 'cancelled' and row['closing']:
            other = _closing_conflict(con_, row['phase'], iid)
            if other is not None:
                raise PlanError(f"its phase has another closing item (#{other}): `edit {other} --not-closing` first, "
                                f"or `edit {iid} --not-closing`")
        index = write.event('reopen-item', row['phase'], iid, reason=reason, state_before=row['state'],
                            note_before=row['done_note'])
        _answer_failures(write, iid, jobs, index, 'reopen')
        stale = [row_[0] for row_ in con_.execute("SELECT on_item FROM deps JOIN items ON items.id = deps.on_item "
                                                  "WHERE deps.item = ? AND items.state = 'cancelled'", (iid,))]
        for on in stale:
            con_.execute('DELETE FROM deps WHERE item = ? AND on_item = ?', (iid, on))
            write.event('release', row['phase'], iid, on=on, why='cancelled while this item was cancelled')
            write.say(f"its dependency on #{on} is dropped: #{on} is cancelled")
        con_.execute("UPDATE items SET state = 'todo', started_ts = NULL, started_by = NULL, ended_ts = NULL, "
                     "ended_by = NULL, done_note = NULL, cancel_reason = NULL WHERE id = ?", (iid,))
        write.lines.insert(0, f"#{iid} reopened by {agent}: {reason}")
        if row['state'] == 'done':
            graph = write.before_graph
            resting = [other for other in write.before.items.values()
                       if other['state'] == 'done' and other['id'] != iid and not graph.problems
                       and _rests_on(graph, ('i', other['id']), ('i', iid))]
            for other in resting:
                write.say(f"{label(other)} was done on the earlier result: reopen it if it must be redone")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def _rests_on(graph: Graph, node: tuple, target: tuple) -> bool:
    seen, stack = set(), [node]
    while stack:
        for prereq, _ in graph.prereq.get(stack.pop(), []):
            if prereq == target:
                return True
            if prereq not in seen:
                seen.add(prereq)
                stack.append(prereq)
    return False


def block(con: sqlite3.Connection, item, agent: str, reason: str, plan: Optional[int] = None) -> dict:
    reason = _reason(reason)

    def change(write, iid):
        row = _item(write.con, iid)
        if row['state'] not in ('todo', 'doing'):
            raise PlanError(f"#{iid} is {row['state']}: nothing to hold")
        if row['hold']:
            if row['hold_by'] == agent and row['hold'] == reason:
                raise AlreadySo(f"#{iid} is held already, by you, for that reason")
            raise PlanError(f"#{iid} is held already by {row['hold_by']}: {row['hold']}")
        write.con.execute('UPDATE items SET hold = ?, hold_by = ?, hold_ts = ? WHERE id = ?',
                          (reason, agent, write.now, iid))
        write.event('block', row['phase'], iid, reason=reason)
        write.lines.insert(0, f"#{iid} blocked by {agent}: {reason}")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def unblock(con: sqlite3.Connection, item, agent: str, note: Optional[str] = None, plan: Optional[int] = None) -> dict:
    def change(write, iid):
        row = _item(write.con, iid)
        if not row['hold']:
            raise PlanError(f"#{iid} is not held")
        write.con.execute('UPDATE items SET hold = NULL, hold_by = NULL, hold_ts = NULL WHERE id = ?', (iid,))
        write.event('unblock', row['phase'], iid, hold=row['hold'], note=note)
        write.lines.insert(0, f"#{iid} unblocked by {agent}")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def depend(con: sqlite3.Connection, item, on: Iterable, agent: str, plan: Optional[int] = None) -> dict:
    on = list(on)
    if not on:
        raise PlanError("--on ITEM...")

    def change(write, iid):
        con_ = write.con
        row = _item(con_, iid)
        if row['state'] == 'cancelled':
            raise PlanError(f"#{iid} is cancelled: only `note`")
        added, mine = [], []
        for ref_ in on:
            other = item_id(con_, ref_, write.plan)
            if other == iid:
                raise PlanError(f"#{iid} can't depend on itself")
            if _item(con_, other)['state'] == 'cancelled':
                raise PlanError(f"#{other} is cancelled: nothing may depend on it")
            existing = con_.execute('SELECT * FROM deps WHERE item = ? AND on_item = ?', (iid, other)).fetchone()
            if existing is not None:
                if existing['created_by'] != agent:
                    raise PlanError(f"#{iid} depends on #{other} already (by {existing['created_by']})")
                mine.append(other)
                continue
            con_.execute('INSERT INTO deps (item, on_item, created_ts, created_by) VALUES (?, ?, ?, ?)',
                         (iid, other, write.now, agent))
            added.append(other)
        if not added:
            raise AlreadySo(f"#{iid} depends on {', '.join(f'#{other}' for other in mine)} already, by you")
        write.event('depend', row['phase'], iid, on=added)
        write.lines.insert(0, f"#{iid} depends on {', '.join(f'#{other}' for other in added)}")
        if row['state'] in ('doing', 'done'):
            graph = Graph(_read_state(con_, write.plan))
            if not graph.problems and graph.unfinished(('i', iid)):
                write.say(f"#{iid} is {row['state']} and now out of order: it waits for unfinished work")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def undepend(con: sqlite3.Connection, item, on: Iterable, agent: str, reason: str, plan: Optional[int] = None) -> dict:
    _reason(reason)
    on = list(on)

    def change(write, iid):
        row = _item(write.con, iid)
        removed = []
        for ref_ in on:
            other = item_id(write.con, ref_, write.plan)
            if write.con.execute('DELETE FROM deps WHERE item = ? AND on_item = ?', (iid, other)).rowcount == 0:
                raise PlanError(f"#{iid} does not depend on #{other}")
            removed.append(other)
        write.event('undepend', row['phase'], iid, on=removed, reason=reason)
        write.lines.insert(0, f"#{iid} no longer depends on {', '.join(f'#{other}' for other in removed)}")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def link(con: sqlite3.Connection, item, agent: str, plan: Optional[int] = None, jobs: Optional[dict] = None,
         job: Iterable[int] = (), branch: Iterable[str] = (), commit: Iterable[str] = (), doc: Iterable[str] = (),
         answers: Iterable[int] = (), manual: bool = False) -> dict:
    """Links jobs (the item in progress), branches, commits and documents; ``answers`` names the failed jobs the new
    link answers; ``manual`` marks the item as never checked off by its jobs."""
    job, answers = [int(number) for number in job], [int(number) for number in answers]
    others = [('branch', value) for value in branch] + [('commit', value) for value in commit] + \
             [('doc', value) for value in doc]
    if not job and not others and not manual:
        raise PlanError("link what? --job ID, --unit UNIT, --branch B, --commit C or --doc PATH")
    if answers and not job:
        raise PlanError("--answers goes with the --job that answers it")

    def change(write, iid):
        con_ = write.con
        row = _item(con_, iid)
        if row['state'] == 'cancelled':
            raise PlanError(f"#{iid} is cancelled")
        if job and row['state'] != 'doing':
            raise PlanError(f"#{iid} is {row['state']}: a job links to an item in progress "
                            f"(`triforce plan start {iid} --job {job[0]} --agent {agent}`)")
        answered = _check_answers(con_, iid, answers, jobs)
        repeats = 0
        for number in job:
            try:
                _link_job(write, iid, number, jobs, answers)
            except AlreadySo:
                repeats += 1
        for kind, value in others:
            existing = con_.execute('SELECT * FROM links WHERE item = ? AND kind = ? AND value = ? AND removed_ts IS NULL',
                                    (iid, kind, value)).fetchone()
            if existing is not None:
                if existing['by'] != agent:
                    raise PlanError(f"{kind} {value} is linked to #{iid} already, by {existing['by']}")
                repeats += 1
                continue
            con_.execute('INSERT INTO links (item, kind, value, ts, by) VALUES (?, ?, ?, ?, ?)',
                         (iid, kind, value, write.now, agent))
            write.say(f"{kind} {value} linked")
        set_manual = manual and not row['manual']
        if repeats == len(job) + len(others) and not set_manual:
            raise AlreadySo(f"#{iid} has those links already, made by you")
        if set_manual:
            con_.execute('UPDATE items SET manual = 1 WHERE id = ?', (iid,))
            write.say(f"#{iid} is manual: its jobs never check it off (results in, then `done` by hand)")
        index = write.event('link', row['phase'], iid, jobs=job, links=[list(pair) for pair in others],
                            answers=answers, manual=set_manual)
        for answered_link in answered:
            write.answer(answered_link['id'], index, f"answered by the link of job {', '.join(map(str, job))}")
            write.say(f"job #{answered_link['value']} answered")
        write.lines.insert(0, f"#{iid} linked by {agent}:")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def check_link(con: sqlite3.Connection, item, agent: str, plan: Optional[int] = None, answers: Iterable[int] = (),
               jobs: Optional[dict] = None) -> dict:
    """What ``triforce job run --item`` asks before the job queues: ``PlanError`` when the item is wrong (unknown, not
    in progress, a closed plan, a bad ``answers``); nothing written."""
    _agent(agent)
    iid = item_id(con, item, plan)
    row = _item(con, iid)
    status = con.execute('SELECT status, version FROM plans WHERE id = ?', (row['plan'],)).fetchone()
    if status['status'] != 'active':
        raise PlanError(f"plan {status['version']} is {status['status']}")
    if row['state'] != 'doing':
        raise PlanError(f"#{iid} is {row['state']}: start it first (`triforce plan start {iid} --agent {agent}`)")
    _check_answers(con, iid, [int(number) for number in answers], jobs)
    return {'ok': True, 'item': iid, 'message': f"#{iid} {row['title']}: a job may link to it"}


def unlink(con: sqlite3.Connection, item, agent: str, reason: str, plan: Optional[int] = None,
           job: Iterable[int] = (), branch: Iterable[str] = (), commit: Iterable[str] = (), doc: Iterable[str] = (),
           jobs: Optional[dict] = None) -> dict:
    _reason(reason)
    wanted = [('job', str(int(number))) for number in job] + [('branch', value) for value in branch] + \
             [('commit', value) for value in commit] + [('doc', value) for value in doc]
    if not wanted:
        raise PlanError("unlink what? --job ID, --branch B, --commit C or --doc PATH")

    def change(write, iid):
        con_ = write.con
        row = _item(con_, iid)
        if row['state'] == 'cancelled':
            raise PlanError(f"#{iid} is cancelled")
        index = write.event('unlink', row['phase'], iid, links=[list(pair) for pair in wanted], reason=reason)
        for kind, value in wanted:
            existing = con_.execute('SELECT * FROM links WHERE item = ? AND kind = ? AND value = ? AND removed_ts IS NULL',
                                    (iid, kind, value)).fetchone()
            if existing is None:
                raise PlanError(f"#{iid} has no {kind} {value} linked")
            con_.execute('UPDATE links SET removed_ts = ?, removed_by = ? WHERE id = ?', (write.now, agent, existing['id']))
            if kind == 'job' and existing['answered_ts'] is None and _job_status(dict(existing), jobs) in FAILED:
                write.answer(existing['id'], index, 'unlink')
                write.say(f"job #{value} ({_job_status(dict(existing), jobs)}) answered by the unlink")
        write.lines.insert(0, f"#{iid} unlinked: {', '.join(f'{kind} {value}' for kind, value in wanted)}")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def ack(con: sqlite3.Connection, item, agent: str, job: int, note: str, plan: Optional[int] = None,
        jobs: Optional[dict] = None) -> dict:
    """Answers a failed or vanished job of the item (any state, any round)."""
    note = _reason(note, 'a note (--note TEXT: what you did about it)')

    def change(write, iid):
        con_ = write.con
        row = _item(con_, iid)
        existing = con_.execute("SELECT * FROM links WHERE item = ? AND kind = 'job' AND value = ? ORDER BY id DESC",
                                (iid, str(int(job)))).fetchone()
        if existing is None:
            raise PlanError(f"job #{job} is not linked to #{iid}")
        if existing['answered_ts'] is not None:
            if existing['answered_by'] == agent and existing['answered_note'] == note:
                raise AlreadySo(f"job #{job} was answered already, by you, with that note")
            raise PlanError(f"job #{job} was answered already by {existing['answered_by']} "
                            f"({existing['answered_note']})")
        status = _job_status(dict(existing), jobs)
        if status not in FAILED and status != 'unreadable':
            raise PlanError(f"job #{job} has not failed ({status}): nothing to answer")
        index = write.event('ack', row['phase'], iid, job=int(job), note=note, status=status)
        write.answer(existing['id'], index, note)
        write.lines.insert(0, f"#{iid}: job #{job} ({status}) answered by {agent}: {note}")
        write.result['item'] = iid
    return _write(con, plan, agent, change, item_ref=item)


def note(con: sqlite3.Connection, agent: str, text: str, plan: Optional[int] = None, item=None,
         phase: Optional[str] = None) -> dict:
    """A note on an item, a phase, or (neither) the plan: an event."""
    text = _reason(text, 'the note')
    if item is not None and phase is not None:
        raise PlanError("one target: ITEM, --phase P or --on-plan")

    def change(write, iid=None):
        con_ = write.con
        phase_id = (_phase_row(con_, write.plan, phase)['id'] if phase is not None
                    else _item(con_, iid)['phase'] if iid is not None else None)
        last = con_.execute('SELECT * FROM events WHERE plan = ? AND item IS ? AND phase IS ? ORDER BY id DESC LIMIT 1',
                            (write.plan, iid, phase_id if iid is None else _item(con_, iid)['phase'])).fetchone()
        if (last is not None and last['action'] == 'note' and last['actor'] == agent
                and json.loads(last['detail']).get('text') == text):
            raise AlreadySo("that note is the last one, by you, already")
        write.event('note', phase_id, iid, text=text)
        write.lines.insert(0, (f"#{iid}" if iid else f"phase {phase}" if phase else f"plan {write.plan_row['version']}")
                           + f": note by {agent}")
        if iid:
            write.result['item'] = iid
    if item is not None:
        return _write(con, plan, agent, change, item_ref=item, allow_closed=False)
    return _write(con, plan, agent, change)


def events(con: sqlite3.Connection, plan: int, since: Optional[float] = None, item: Optional[int] = None,
           agent: Optional[str] = None) -> list:
    """The plan's history, oldest first (``detail`` decoded)."""
    where, args = ['plan = ?'], [plan]
    if since is not None:
        where.append('ts >= ?')
        args.append(since)
    if item is not None:
        where.append('item = ?')
        args.append(item)
    if agent is not None:
        where.append('actor = ?')
        args.append(agent)
    out = _rows(con, f"SELECT * FROM events WHERE {' AND '.join(where)} ORDER BY id", args)
    for row in out:
        row['detail'] = json.loads(row['detail'])
    return out


def recent_events(con: sqlite3.Connection, plan: int, per_item: int = 10) -> list:
    """Each item's last ``per_item`` events and the plan's and phases' last ones, oldest first."""
    out = _rows(con, 'SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY item ORDER BY id DESC) AS n '
                     'FROM events WHERE plan = ?) WHERE n <= ? ORDER BY id', (plan, per_item))
    for row in out:
        row.pop('n', None)
        row['detail'] = json.loads(row['detail'])
    return out


# ------------------------------------------------------------------------------------------------ the template

def _i(key, title, after=(), closing=False, lead=False, description=''):
    return {'key': key, 'title': title, 'after': tuple(after), 'closing': closing, 'lead': lead,
            'description': description}


DATA_FREEZE = ('data-freeze',)
# The template (docs/run-plan.md §1): phases in order, each with its gate (phases and item keys), its items and their
# dependencies inside it.  '<group>' items are made once per teacher group (``new_plan``'s ``groups``).
TEMPLATE = (
    {'key': 'decide', 'title': 'Planning and decisions', 'gate': (), 'items': (
        _i('changes', "The owner's change list for the version (decisions.md)"),
        _i('carry-over', "The previous retrospective read; carry-overs into the backlog"),
        _i('scope', 'The scope frozen: what goes in, what waits', after=('changes', 'carry-over')))},
    {'key': 'build', 'title': 'Build and review', 'gate': (), 'items': (
        _i('int-branch', 'The integration branch cut'),
        _i('merged', 'Every change merged', closing=True, lead=True,
           description='Every change merged by the lead, the suites green with --build.'))},
    {'key': 'data', 'title': 'Data: walk, tracks, harvest, tables', 'gate': (), 'items': (
        _i('data-freeze', 'The frozen data worktree cut at a reviewed commit'),
        _i('walk', 'States re-walked, entry_states audit clean', after=DATA_FREEZE),
        _i('harvest', 'Whole-game arrivals harvested from the previous version', after=DATA_FREEZE),
        _i('chain-hp', 'The hearts and bombs table (chain_hp)', after=DATA_FREEZE),
        _i('heart-value', 'Heart values (heart_value)', after=DATA_FREEZE),
        _i('entry-rule', "The reset rule's table (entry_rule)", after=DATA_FREEZE),
        _i('tracks', 'Tracks rebuilt and pinned', after=DATA_FREEZE),
        _i('demos', 'Demonstrations recorded', after=DATA_FREEZE),
        _i('preflight-1', 'Preflight card for stage 1 (P1-P6)',
           after=('walk', 'harvest', 'chain-hp', 'heart-value', 'entry-rule', 'tracks', 'demos')))},
    {'key': 'stage1', 'title': 'Stage 1: the teachers, by group', 'gate': ('phase:data', 'merged'), 'items': (
        _i('teacher-<group>', 'Teacher: <group>'),)},
    {'key': 'reads', 'title': 'Quick reads', 'gate': (), 'items': (
        _i('read-<group>', 'Read: <group>', after=('teacher-<group>',),
           description='P11: health, 100 episodes a start beside the last teacher.'),
        _i('exit-<group>', 'Exit check: <group>', after=('read-<group>',),
           description="python -m triforce.lab.teacher_check against the last generation's teacher (docs/lab.md "
                       "\"A teacher's exit check\"): done when the card is PASS, or each LOOK is explained and "
                       "accepted or fixed on the record."),
        _i('teachers-team', 'Store team genN-teachers', closing=True,
           description="After every read and exit check; a fallback teacher's included."),
        _i('team-chains', "The team's chains, 300 runs a scope", after=('teachers-team',)))},
    {'key': 'stage2', 'title': 'Stage 2: the student', 'gate': ('phase:reads',), 'items': (
        _i('record', 'The recording'),
        _i('imitate', 'The copy (imitation)', after=('record',)),
        _i('correct', 'The correction round', after=('imitate',)),
        _i('student-sets', "The student's official sets", after=('correct',)))},
    {'key': 'review', 'title': "The owner's review", 'gate': ('phase:stage2',), 'items': (
        _i('review-package', 'The review package on the student'),
        _i('owner-watched', 'The owner watched; notes into the backlog', after=('review-package',)),
        _i('arms', 'The PPO arms decided', after=('owner-watched',)))},
    {'key': 'ppo', 'title': 'PPO arms', 'gate': ('phase:review',), 'items': (
        _i('ppo-harvest', "The student's whole games harvested for the arms' starts"),
        _i('preflight-ppo', 'The preflight per arm (P7)', after=('ppo-harvest',)),
        _i('arms-entered', 'The decided arms entered as items', lead=True,
           description="The lead's: keeps the phase from reading done before the arms are in."))},
    {'key': 'pick', 'title': 'Official sets and the pick', 'gate': ('phase:ppo',), 'items': (
        _i('official-sets', "Each candidate's official sets"),
        _i('pick', 'The pick, paired against the previous version', after=('official-sets',)))},
    {'key': 'land', 'title': 'Landing', 'gate': ('phase:pick',), 'items': (
        _i('bump', 'VERSION bump and model-versions.md'),
        _i('store-team', 'The store team'),
        _i('replays', 'Replays landed (triforce land): the official sets and their products'),
        _i('tag', 'The tag pushed', closing=True),
        _i('backup', "The backups: the store's and `triforce plan backup`", after=('tag',)),
        _i('agents-now', 'AGENTS "Where things stand"', after=('tag',)))},
    {'key': 'retro', 'title': 'Retrospective', 'gate': ('phase:land',), 'items': (
        _i('retro', 'The retrospective written'),
        _i('mistakes', 'The training-mistakes ledger and preflight updated'))},
)


def _apply_template(con, plan: int, agent: str, groups: list, now: float):
    keys: dict = {}
    pending = []
    for position, phase in enumerate(TEMPLATE, 1):
        phase_id = con.execute('INSERT INTO phases (plan, key, title, description, position, created_ts, created_by) '
                               "VALUES (?, ?, ?, '', ?, ?, ?)",
                               (plan, phase['key'], phase['title'], position, now, agent)).lastrowid
        keys['phase:' + phase['key']] = phase_id
        place = 0
        for spec in phase['items']:
            for group in (groups if '<group>' in spec['key'] else [None]):
                fill = (lambda text, group=group: text if group is None else text.replace('<group>', group))
                place += 1
                iid = con.execute('INSERT INTO items (plan, phase, key, title, description, owner, state, closing, '
                                  "position, created_ts, created_by) VALUES (?, ?, ?, ?, ?, ?, 'todo', ?, ?, ?, ?)",
                                  (plan, phase_id, _item_key(fill(spec['key'])), fill(spec['title']),
                                   spec['description'], agent if spec['lead'] else None, int(spec['closing']), place,
                                   now, agent)).lastrowid
                keys[fill(spec['key'])] = iid
                pending.append((iid, [fill(after) for after in spec['after']]))
        pending.append((('gate', phase_id), list(phase['gate'])))
    for target, afters in pending:
        for after in afters:
            if isinstance(target, tuple):
                column = 'on_phase' if after.startswith('phase:') else 'on_item'
                con.execute(f'INSERT INTO gates (phase, {column}, created_ts, created_by) VALUES (?, ?, ?, ?)',
                            (target[1], keys[after], now, agent))
            else:
                con.execute('INSERT INTO deps (item, on_item, created_ts, created_by) VALUES (?, ?, ?, ?)',
                            (target, keys[after], now, agent))


# ------------------------------------------------------------------------------------------------ derive

STATE_WORDS = {'planned': 'planned', 'ready': 'ready', 'in_progress': 'in progress', 'blocked': 'blocked',
               'done': 'done', 'cancelled': 'cancelled', 'queued': 'queued', 'no_job': 'no job running'}
ENDED_LIKE = (*q.ENDED, 'vanished', 'replaced')


def _job_info(link: dict, item: dict, rows: Optional[dict], now: float) -> dict:
    """One job link as the snapshot's ``JOB`` (docs/run-plan.md "The snapshot")."""
    number = int(link['value'])
    status = _job_status(link, rows)
    row = None if rows is None else rows.get(number)
    real = row if status not in ('vanished', 'replaced', 'unreadable') else None
    left = q.time_left(real, now) if real is not None and status in q.LIVE else None
    failure = None
    if status in ('failed', 'interrupted', 'timeout', q.OVER_BUDGET, 'dead', 'skipped'):
        ran = (None if real.get('admitted_ts') is None or real.get('finished_ts') is None
               else real['finished_ts'] - real['admitted_ts'])
        failure = (f"job #{number} {status}" + ('' if real.get('exit_code') is None else f", exit {real['exit_code']}")
                   + ('' if ran is None else f", {dur(ran)} in"))
    elif status == 'vanished':
        failure = f"job #{number} is not in the queue any more"
    elif status == 'replaced':
        failure = f"job #{number} is another job now ({_when(row.get('queued_ts'))}, {row.get('name')})"
    slow = None
    if real is not None and (real.get('speed_mark') or {}).get('state') == 'slow':
        try:
            slow = jobspeed.slow_line(None, real)
        except (KeyError, TypeError, ValueError):
            slow = 'SLOW'
    return {'job': number, 'name': link['job_name'], 'linked_ts': link['ts'], 'linked_by': link['by'],
            'current': item['started_ts'] is not None and link['ts'] >= item['started_ts']
            and link['removed_ts'] is None,
            'answered': link['answered_ts'] is not None, 'removed': link['removed_ts'] is not None,
            'status': status, 'row': real, 'tags': None if real is None else q.tags(real, now),
            'time_left': left, 'time_left_text': '' if left is None else f"~{dur(left)}",
            'once_it_starts': status == 'queued', 'overrun': bool(real is not None and q.overrun(real, now)),
            'slow': slow, 'failure': failure}


def _percent(row: Optional[dict]) -> Optional[int]:
    for report in ((row or {}).get('progress') or {}).values():
        if report.get('total'):
            return int(100 * min(1.0, (report.get('done') or 0) / report['total']))
    return None


def _job_phrase(job: dict, head: bool = False) -> str:
    """``job #5501 running 62% · ~40m left`` / ``job #5501 queued · ~1h once it starts``."""
    if job['status'] == 'queued':
        return f"job #{job['job']} queued" + (f" · ~{dur(job['time_left'])} once it starts"
                                              if job['time_left'] is not None else '')
    percent = _percent(job['row'])
    status = '' if head and job['status'] == 'running' else f" {job['status']}"
    return (f"job #{job['job']}{status}" + (f" {percent}%" if percent is not None else '')
            + (f" · ~{dur(job['time_left'])} left" if job['time_left'] is not None else '')
            + (' · SLOW' if job['slow'] else '') + (' · OVERRUN' if job['overrun'] else ''))


class View:
    """Everything shown of one plan, derived from its record and the queue's rows (``derive``)."""

    def __init__(self, state: PlanState, rows: Optional[dict], now: float, also_linked: Iterable[int] = ()):
        self.state, self.rows, self.now = state, rows, now
        self.jobs = {iid: [_job_info(link, item, rows, now) for link in state.links.get(iid, [])
                           if link['kind'] == 'job'] for iid, item in state.items.items()}
        self.auto = {iid: completed for iid, item in state.items.items()
                     if (completed := auto_done(item, state.links.get(iid, []), rows)) is not None}
        effective = dict(state.items)
        for iid in self.auto:
            effective[iid] = {**state.items[iid], 'state': 'done'}
        self.effective = PlanState(state.plan, state.phases, effective, state.deps, state.dep_rows, state.gates,
                                   state.links, state.former, state.removed_phases)
        self.graph = Graph(self.effective)
        self.inconsistent = (f"the record is inconsistent: {'; '.join(self.graph.problems)}"
                             if self.graph.problems else None)
        self.item_state = {iid: self._state(iid) for iid in state.items}
        self.item_look = {iid: self._look(iid) for iid in state.items}
        self.marks = {iid: self._marks(iid) for iid in state.items}
        self.phase_state = {phase['id']: self._phase_state(phase) for phase in state.phases}
        linked = set(also_linked) | state.job_ids()
        self.unplanned = ([] if rows is None or state.plan['status'] != 'active' else
                          [row for number, row in sorted(rows.items()) if row.get('status') == 'running'
                           and row.get('verb') not in q.TOOL_VERBS and number not in linked])

    # ---- items

    def finished(self, node: tuple) -> bool:
        return self.graph.finished.get(node, False)

    def unanswered(self, iid: int) -> list:
        return [job for job in self.jobs[iid] if job['current'] and not job['answered'] and job['failure']]

    def _state(self, iid: int) -> str:
        item = self.effective.items[iid]
        stored = item['state']
        if stored in ('done', 'cancelled'):
            return stored
        if item['hold'] or (stored == 'doing' and self.unanswered(iid)):
            return 'blocked'
        if stored == 'doing':
            return 'in_progress'
        return 'ready' if not self.graph.problems and not self.graph.unfinished(('i', iid)) else 'planned'

    def _look(self, iid: int) -> str:
        """The item's icon (``LOOKS``): its state, an item in progress split by its current live jobs."""
        state = self.item_state[iid]
        if state != 'in_progress' or self.rows is None:
            return state
        live = [job['status'] for job in self.jobs[iid] if job['current'] and job['status'] in q.LIVE]
        if 'running' in live:
            return 'in_progress'
        return 'queued' if live else 'no_job'

    def blocked_text(self, iid: int) -> Optional[str]:
        if self.item_state[iid] != 'blocked':
            return None
        item = self.state.items[iid]
        texts = ([item['hold']] if item['hold'] else []) + [job['failure'] for job in self.unanswered(iid)]
        return '; '.join(texts)

    def results_in(self, iid: int) -> bool:
        item = self.state.items[iid]
        current = [job for job in self.jobs[iid] if job['current']]
        return (bool(item['manual']) and item['state'] == 'doing' and self.rows is not None and bool(current)
                and all(job['status'] in ENDED_LIKE for job in current) and not self.unanswered(iid))

    def _root(self, node: tuple) -> Optional[tuple]:
        """The nearest prerequisite of ``node`` (breadth first, over unfinished nodes) that is not done: an item, or
        an empty phase's end."""
        seen, frontier = {node}, [node]
        while frontier:
            following = []
            for current in frontier:
                for prereq in self.graph.unfinished(current):
                    if prereq in seen:
                        continue
                    seen.add(prereq)
                    if prereq[0] == 'i' and self.effective.items[prereq[1]]['state'] != 'done':
                        return prereq
                    if prereq[0] == 'e' and not self.state.phase_items(prereq[1]):
                        return prereq
                    following.append(prereq)
            frontier = following
        return None

    def _direct_items(self, node: tuple) -> list:
        """The items ``node`` waits for directly, looking through phase starts and ends."""
        out, stack, seen = [], list(self.graph.prereq.get(node, [])), set()
        while stack:
            prereq, _ = stack.pop()
            if prereq in seen:
                continue
            seen.add(prereq)
            if prereq[0] == 'i':
                out.append(prereq)
            else:
                stack.extend(self.graph.prereq.get(prereq, []))
        return out

    def _root_text(self, root: Optional[tuple]) -> str:
        if root is None:
            return '?'
        if root[0] == 'i':
            return f"#{root[1]}"
        return f"phase {self.state.phase(root[1])['key']} (no items yet)"

    def _marks(self, iid: int) -> list:
        item = self.state.items[iid]
        marks = []
        if self.results_in(iid):
            marks.append({'mark': 'results_in', 'text': 'results in: read and check off', 'root': None})
        state = self.effective.items[iid]['state']
        if state in ('doing', 'done') and not self.graph.problems and self.graph.unfinished(('i', iid)):
            root = self._root(('i', iid))
            direct = [node for node in self._direct_items(('i', iid))
                      if self.effective.items[node[1]]['state'] != 'done']
            empty_direct = [node for node in self.graph.unfinished(('i', iid)) if node[0] == 's'
                            and any(p[0] == 'e' and not self.state.phase_items(p[1])
                                    for p in self.graph.unfinished(node))]
            root_id = root[1] if root and root[0] == 'i' else None
            if direct or empty_direct:
                marks.append({'mark': 'out_of_order', 'root': root_id,
                              'text': f"out of order: {self._root_text(root)} is not done"})
            else:
                marks.append({'mark': 'rests_on', 'root': root_id, 'text': f"rests on {self._root_text(root)}"})
        if item['anyway']:
            marks.append({'mark': 'anyway', 'text': f"anyway: {item['anyway']}", 'root': None})
        return marks

    def time_left(self, iid: int) -> tuple:
        """(seconds or None, text, over its estimate)."""
        item = self.effective.items[iid]
        if item['state'] in ('done', 'cancelled'):
            return 0.0, '', False
        live = [job['time_left'] for job in self.jobs[iid]
                if job['current'] and job['status'] in q.LIVE and job['time_left'] is not None]
        if live:
            return max(live), f"~{dur(max(live))}", False
        if item['estimate'] is None:
            return None, '', False
        if item['state'] == 'doing' and item['started_ts'] is not None:
            left = item['estimate'] - (self.now - item['started_ts'])
            if left <= 0:
                return 0.0, 'over its estimate', True
            return left, dur(left), False
        return item['estimate'], dur(item['estimate']), False

    # ---- phases

    def _phase_state(self, phase: dict) -> str:
        items = self.effective.phase_items(phase['id'])
        live = [item for item in items if item['state'] != 'cancelled']
        if not items:
            return 'empty'
        if not live:
            return 'dropped'
        if not self.graph.problems and all(self.finished(('i', item['id'])) for item in live):
            return 'done'
        if all(item['state'] == 'done' for item in live):
            return 'done_rests'
        if any(item['state'] == 'doing' for item in live):
            return 'active'
        return 'open' if self.finished(('s', phase['id'])) else 'waiting'

    def counts(self, items: Iterable[int]) -> dict:
        out = {name: 0 for name in SHOWN}
        for iid in items:
            out[self.item_state[iid]] += 1
        return out

    def look_counts(self, items: Iterable[int]) -> dict:
        """``counts`` with the items in progress split by look: 'in_progress' (a job runs), 'queued', 'no_job'."""
        out = {name: 0 for name in LOOKS}
        for iid in items:
            out[self.item_look[iid]] += 1
        return out

    # ---- texts

    def _waits_on(self, iid: int) -> str:
        items = list(dict.fromkeys(node for node in self.graph.unfinished(('i', iid)) if node[0] == 'i'))
        if items:
            return ' · waits on ' + ', '.join(f"#{node[1]}" for node in items)
        phase = self.state.phase(self.state.items[iid]['phase'])
        return f" · waits for phase {phase['key']} to start"

    def state_phrase(self, iid: int, head: bool = False) -> str:
        """``IN PROGRESS · job #5501 running 62% · ~40m left``, ``planned · waits on #61``, ``BLOCKED: ... (Dec 9)``;
        ``head``: the head's words (``in progress, job #5530 41% · ~4h10m left``)."""
        state = self.item_state[iid]
        item = self.state.items[iid]
        if state == 'in_progress':
            live = [job for job in self.jobs[iid] if job['current'] and job['status'] in q.LIVE]
            word = 'in progress' if head else 'IN PROGRESS'
            if self.results_in(iid):
                return f"{word} · results in"
            if live:
                return (f"{word}, " if head else f"{word} · ") + ' · '.join(_job_phrase(job, head) for job in live)
            return word + (f" since {_when(item['started_ts'])}" if item['started_ts'] else '')
        if state == 'blocked':
            when = f" ({_date(item['hold_ts'])})" if item['hold'] else ''
            return f"{'blocked' if head else 'BLOCKED'}: {self.blocked_text(iid)}{when}"
        if state == 'planned':
            return 'planned' + ('' if head else self._waits_on(iid))
        if state == 'done':
            mark = next((mark for mark in self.marks[iid] if mark['mark'] in ('out_of_order', 'rests_on')), None)
            return 'done' + (f" · {mark['text']}" if mark else '') + (' by its jobs' if iid in self.auto else '')
        return state

    def node_text(self, node: tuple, ahead: Optional[int] = None) -> str:
        """A node's line; ``ahead`` (an item at the root of its own tree): the items ahead of it."""
        kind, ident = node
        if kind == 'i':
            item = self.state.items[ident]
            phase = self.state.phase(item['phase'])
            if ahead is not None:
                where = phase['key'] + (f", {item['owner']}" if item['owner'] else '')
                state = STATE_WORDS[self.item_state[ident]].upper()
                return (f"{label(item)} ({where}) is {state}: "
                        + (f"{ahead} item{'s' if ahead != 1 else ''} ahead of it" if ahead else 'nothing ahead of it'))
            return f"{label(item)} ({item['owner'] or '—'}) {self.state_phrase(ident)}"
        phase = self.state.phase(ident)
        if kind == 's':
            parts = []
            for prereq in self.graph.unfinished(node):
                if prereq[0] == 'e':
                    parts.append(self._end_phrase(prereq[1], short=True))
                else:
                    parts.append(label(self.state.items[prereq[1]]))
            if not parts:
                return f"phase {phase['key']} can start"
            joined = parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
            return f"phase {phase['key']} starts after {joined}"
        return self._end_phrase(ident)

    def _end_phrase(self, phase_id: int, short: bool = False) -> str:
        phase = self.state.phase(phase_id)
        live = self.effective.phase_items(phase_id, cancelled=False)
        if not self.state.phase_items(phase_id):
            return f"phase {phase['key']} ({'no items yet' if short else 'has no items yet'})"
        left = sum(1 for item in live if not self.finished(('i', item['id'])))
        return f"phase {phase['key']} ({left} of {len(live)} items left)"

    def node_state(self, node: tuple) -> str:
        kind, ident = node
        if kind == 'i':
            return self.item_state[ident]
        if kind == 'e':
            return self.phase_state[ident]
        return 'open' if self.finished(node) else 'waiting'

    # ---- the walks

    def _target(self, item=None, phase: Optional[str] = None) -> tuple:
        if phase is not None:
            row = self.state.phase_key(phase)
            if row is None:
                raise PlanError(f"no phase {phase}{_suggest(phase, [p['key'] for p in self.state.phases])}")
            return ('s', row['id'])
        iid = item if isinstance(item, int) else int(str(item).lstrip('#'))
        if iid not in self.state.items:
            raise PlanError(f"no item #{iid} in plan {self.state.plan['version']}")
        return ('i', iid)

    def tree(self, node: tuple) -> dict:
        """What blocks ``node``: its unfinished prerequisites as a tree, each node expanded once (a later mention is
        ``repeat``), pruned at finished nodes."""
        seen = set()

        def build(current: tuple, root: bool = False) -> dict:
            seen.add(current)
            children = []
            if not self.graph.problems:
                for prereq in dict.fromkeys(self.graph.unfinished(current)):
                    if prereq in seen:
                        children.append({'ref': ref(prereq), 'state': self.node_state(prereq),
                                         'text': self._repeat_text(prereq), 'repeat': True, 'children': []})
                    else:
                        children.append(build(prereq))
            text = self.node_text(current) if not root or current[0] != 'i' else ''
            return {'ref': ref(current), 'state': self.node_state(current), 'text': text, 'repeat': False,
                    'children': children}

        out = build(node, root=True)
        if node[0] == 'i':
            out['text'] = self.node_text(node, ahead=self._count_items(out))
        return out

    def _repeat_text(self, node: tuple) -> str:
        if node[0] == 'i':
            return f"#{node[1]}: see above"
        return f"phase {self.state.phase(node[1])['key']}: see above"

    @staticmethod
    def _count_items(tree: dict) -> int:
        found = set()

        def walk(node):
            if 'item' in node['ref'] and node is not tree:
                found.add(node['ref']['item'])
            for child in node['children']:
                walk(child)
        walk(tree)
        return len(found)

    def frontier(self, node: tuple) -> list:
        """The unfinished prerequisites (transitively) whose own prerequisites are all finished: items, and empty
        phases' ends, in the order the tree meets them."""
        out, seen, stack = [], {node}, [node]
        order = []
        while stack:
            current = stack.pop()
            order.append(current)
            for prereq in reversed(list(dict.fromkeys(self.graph.unfinished(current)))):
                if prereq not in seen:
                    seen.add(prereq)
                    stack.append(prereq)
        for current in order[1:]:
            if not self.graph.unfinished(current) and (current[0] == 'i' or
                                                       (current[0] == 'e' and not self.state.phase_items(current[1]))):
                out.append(current)
        return out

    def blockers(self, item=None, phase: Optional[str] = None) -> dict:
        """{'tree', 'frontier': [ref], 'left'} for an item or (``phase``) a phase's start."""
        node = self._target(item, phase)
        tree = self.tree(node)
        return {'tree': tree, 'frontier': [ref(found) for found in self.frontier(node)],
                'left': self._count_items(tree) if node[0] == 'i' else self._count_items_all(tree)}

    def _count_items_all(self, tree: dict) -> int:
        found = set()

        def walk(node):
            if 'item' in node['ref']:
                found.add(node['ref']['item'])
            for child in node['children']:
                walk(child)
        walk(tree)
        return len(found)

    def _weight(self, node: tuple) -> tuple:
        if node[0] != 'i':
            return 0.0, 0, 0
        left = self.time_left(node[1])[0]
        return (left or 0.0), (1 if left is None else 0), 1

    def long_pole(self, item=None, phase: Optional[str] = None) -> dict:
        """The chain of unfinished nodes ending at the target with the most time left (ties: more items without an
        estimate, then more items), head first; its head and the last leg."""
        node = self._target(item, phase)
        best: dict = {}
        if not self.graph.problems:
            for current in self.graph.order:
                if self.finished(current):
                    continue
                weight = self._weight(current)
                chains = [best[prereq] for prereq in self.graph.unfinished(current) if prereq in best]
                below = max(chains, key=lambda chain: chain[0], default=((0.0, 0, 0), []))
                key = tuple(a + b for a, b in zip(weight, below[0]))
                best[current] = (key, below[1] + [current])
        chains = [best[prereq] for prereq in self.graph.unfinished(node) if prereq in best] if best else []
        (seconds, unknown, _), path = max(chains, key=lambda chain: chain[0], default=((0.0, 0, 0), []))
        shown = [current for current in path if current[0] == 'i'
                 or (current[0] == 'e' and not self.state.phase_items(current[1]))]
        head = shown[0] if shown else None
        tree = self.tree(node)
        left = self._count_items_all(tree) - (1 if node[0] == 'i' else 0)
        return {'refs': [ref(current) for current in shown], 'seconds': float(seconds), 'unknown': unknown,
                'text': ' → '.join(self._pole_part(current) for current in shown),
                'head': None if head is None else ref(head), 'head_text': self._head_text(head),
                'last_leg': self._last_leg(head), 'left': left,
                'eta_text': '' if not left else self.eta_text(seconds, unknown)}

    @staticmethod
    def eta_text(seconds: float, unknown: int) -> str:
        return f"at the earliest {dur(seconds)}" + (
            f" ({unknown} item{'s' if unknown != 1 else ''} without an estimate)" if unknown else '')

    def _pole_part(self, node: tuple) -> str:
        if node[0] == 'e':
            return f"phase {self.state.phase(node[1])['key']} (no items yet)"
        item = self.state.items[node[1]]
        left = self.time_left(node[1])[0]
        return f"{label(item)} {ICON[self.item_look[node[1]]]}" + (f" {dur(left)}" if left else '')

    def _head_text(self, head: Optional[tuple]) -> str:
        if head is None:
            return ''
        if head[0] == 'e':
            return f"phase {self.state.phase(head[1])['key']} has no items yet"
        item = self.state.items[head[1]]
        return f"{label(item)} ({item['owner'] or '—'}), {self.state_phrase(head[1], head=True)}"

    def _last_leg(self, head: Optional[tuple]) -> Optional[dict]:
        if head is None:
            return None
        if head[0] == 'e':
            key = self.state.phase(head[1])['key']
            return {'phase': key, 'item': None, 'done': 0, 'total': 0, 'left': 0,
                    'text': f"not yet: phase {key} has no items yet"}
        item = self.state.items[head[1]]
        phase = self.state.phase(item['phase'])
        live = self.effective.phase_items(phase['id'], cancelled=False)
        left = [other for other in live if not self.finished(('i', other['id']))]
        done_count = sum(1 for other in live if other['state'] == 'done')
        if len(left) == 1 and left[0]['id'] == item['id']:
            return {'phase': phase['key'], 'item': item['id'], 'done': done_count, 'total': len(live), 'left': 1,
                    'text': f"phase {phase['key']}, {done_count} of {len(live)} done: {label(item)} is the last"}
        return {'phase': phase['key'], 'item': None, 'done': done_count, 'total': len(live), 'left': len(left),
                'text': f"not yet: {len(left)} left in {phase['key']}"}

    def ready(self) -> list:
        """[(phase key, [item ids])] of the items shown ready, phases in order."""
        out = []
        for phase in self.state.phases:
            ids = [item['id'] for item in self.state.phase_items(phase['id']) if self.item_state[item['id']] == 'ready']
            if ids:
                out.append((phase['key'], ids))
        return out

    def who(self) -> list:
        """[{'agent', 'items', 'unplanned'}]: in-progress and blocked items by owner, unplanned running jobs by agent."""
        agents: dict = {}
        for iid, item in self.state.items.items():
            if self.item_state[iid] in ('in_progress', 'blocked') and item['owner']:
                agents.setdefault(item['owner'], {'items': [], 'unplanned': []})['items'].append(iid)
        for row in self.unplanned:
            agents.setdefault(row.get('agent') or '?', {'items': [], 'unplanned': []})['unplanned'].append(row['id'])
        return [{'agent': name, **value} for name, value in sorted(agents.items(), key=lambda pair: pair[0].lower())]

    def default_target(self) -> Optional[str]:
        return next((phase['key'] for phase in self.state.phases if self.phase_state[phase['id']] == 'waiting'), None)

    def needed_by(self, iid: int) -> list:
        out = []
        for node, edges in self.graph.prereq.items():
            for prereq, why in edges:
                if prereq == ('i', iid):
                    out.append({'ref': ref(node), 'why': 'gate' if node[0] == 's' else why})
        return out


def derive(state: PlanState, rows: Optional[dict], now: float, also_linked: Iterable[int] = ()) -> View:
    """Every derived state of ``state`` (``View``), with the queue's ``rows`` ({id: row}; None: the queue could not
    be read, and nothing is derived from it).  ``also_linked``: job ids other plans link (not "unplanned").  An
    inconsistent record gives a view whose ``inconsistent`` says why; it never raises."""
    return View(state, rows, now, also_linked)


# ------------------------------------------------------------------------------------------------ the snapshot

def event_text(event: dict) -> str:
    """One event in words: ``Lead added #4 to stage1``, ``GanonScout: note text``."""
    detail, actor, action, item = event['detail'], event['actor'], event['action'], event['item']
    target = f"#{item}" if item else ''
    if action == 'add':
        return f"{actor} added {target}: {detail.get('title')}"
    if action == 'start':
        return f"{actor} started {target}" + (f"; job #{detail['job']} linked" if detail.get('job') else '') + (
            f"; owner {detail.get('owner')}" if detail.get('owner') and detail.get('owner') != actor else '')
    if action == 'done':
        return f"{actor}: {target} done" + (' by its jobs' if detail.get('auto') else '') + f": {detail.get('note')}"
    if action == 'note':
        return f"{actor}: {detail.get('text')}"
    if action == 'link':
        what = [f"job #{number}" for number in detail.get('jobs') or []] + [
            f"{kind} {value}" for kind, value in detail.get('links') or []]
        return f"{actor} linked {', '.join(what) or 'nothing'} to {target}" + (
            f" (answers {', '.join(f'#{n}' for n in detail['answers'])})" if detail.get('answers') else '')
    if action == 'depend':
        return f"{actor}: {target} depends on {', '.join(f'#{n}' for n in detail.get('on') or [])}"
    if action == 'plan-rename':
        return f"{actor} renamed the plan {detail.get('old')} → {detail.get('new')}"
    if action in ('phase-add', 'phase-remove'):
        return f"{actor}: phase {detail.get('key')} {'added' if action == 'phase-add' else 'removed'}" + (
            f": {detail['reason']}" if detail.get('reason') else '')
    words = action.replace('-', ' ')
    why = detail.get('reason') or detail.get('note')
    return f"{actor}: {words} {target}".rstrip() + (f": {why}" if why else '')


def _event_dict(event: dict) -> dict:
    return {'id': event['id'], 'ts': event['ts'], 'actor': event['actor'], 'action': event['action'],
            'phase': event.get('phase_key'), 'item': event['item'], 'detail': event['detail'],
            'text': event_text(event)}


def _target_dict(view: View, phase_key: str) -> dict:
    found = view.blockers(phase=phase_key)
    pole = view.long_pole(phase=phase_key)
    return {'left': found['left'], 'blockers': found['tree'], 'frontier': found['frontier'],
            'long_pole': {'refs': pole['refs'], 'seconds': pole['seconds'], 'unknown': pole['unknown'],
                          'text': pole['text']},
            'eta_text': pole['eta_text'], 'head': pole['head'], 'head_text': pole['head_text'],
            'last_leg': pole['last_leg']}


def snapshot(view: View, events_: Iterable[dict] = ()) -> dict:
    """One plan's JSON-safe dict (``PLAN`` in docs/run-plan.md "The snapshot"); ``events_``: ``recent_events``."""
    state = view.state
    keys = {phase['id']: phase['key'] for phase in [*state.phases, *state.removed_phases.values()]}
    by_item: dict = {}
    for event in events_:
        event = {**event, 'phase_key': keys.get(event.get('phase'))}
        by_item.setdefault(event['item'], []).append(_event_dict(event))
    phases = []
    for phase in state.phases:
        ids = [item['id'] for item in state.phase_items(phase['id'])]
        gate = []
        for kind, ident in state.gates.get(phase['id'], []):
            node = ('e', ident) if kind == 'phase' else ('i', ident)
            other = state.phase(ident) if kind == 'phase' else None
            gate.append({'ref': ref(node), 'finished': view.finished(node),
                         'backwards': bool(other and other['position'] > phase['position'])})
        start = ('s', phase['id'])
        unmet = [] if view.graph.problems else view.graph.unfinished(start)
        names = [f"phase {state.phase(node[1])['key']}" if node[0] == 'e' else label(state.items[node[1]])
                 for node in unmet]
        met = view.finished(start)
        pstate = view.phase_state[phase['id']]
        gate_text = ('' if met else 'gate not met: waiting on ' + ', '.join(names) if pstate == 'active'
                     else 'waiting on ' + ', '.join(names))
        closing = next((item['id'] for item in state.phase_items(phase['id'], cancelled=False) if item['closing']),
                       None)
        rests = None
        if pstate == 'done_rests':
            root = view._root(('e', phase['id']))
            rests = root[1] if root and root[0] == 'i' else None
        phases.append({'key': phase['key'], 'title': phase['title'], 'description': phase['description'],
                       'position': phase['position'], 'state': pstate, 'rests_on': rests, 'gate': gate,
                       'gate_met': met, 'gate_text': gate_text, 'items': ids, 'closing': closing,
                       'counts': view.counts(ids), 'looks': view.look_counts(ids),
                       'target': _target_dict(view, phase['key']) if not view.graph.problems else _empty_target()})
    items = []
    for iid, item in state.items.items():
        left, left_text, over = view.time_left(iid)
        node = ('i', iid)
        found = view.blockers(iid) if not view.graph.problems else {'tree': None, 'frontier': []}
        items.append({
            'id': iid, 'key': item['key'], 'title': item['title'], 'description': item['description'],
            'phase': keys.get(item['phase']), 'position': item['position'], 'owner': item['owner'],
            'stored': item['state'], 'state': view.item_state[iid], 'look': view.item_look[iid],
            'finished': view.finished(node),
            'closing': bool(item['closing']), 'manual': bool(item['manual']), 'auto_done': iid in view.auto,
            'hold': ({'reason': item['hold'], 'by': item['hold_by'], 'ts': item['hold_ts']} if item['hold'] else None),
            'blocked_text': view.blocked_text(iid), 'marks': view.marks[iid],
            'estimate': item['estimate'], 'time_left': left, 'time_left_text': left_text, 'over_estimate': over,
            'created_ts': item['created_ts'], 'created_by': item['created_by'], 'started_ts': item['started_ts'],
            'ended_ts': item['ended_ts'], 'done_note': item['done_note'], 'cancel_reason': item['cancel_reason'],
            'anyway': item['anyway'],
            'waits_for': [{'ref': ref(prereq), 'finished': view.finished(prereq), 'why': why}
                          for prereq, why in view.graph.prereq.get(node, [])],
            'needed_by': view.needed_by(iid),
            'jobs': view.jobs[iid],
            'links': [{'kind': link['kind'], 'value': link['value'], 'ts': link['ts'], 'by': link['by'],
                       'removed': link['removed_ts'] is not None}
                      for link in state.links.get(iid, []) if link['kind'] != 'job'],
            'blockers': found['tree'], 'frontier': found['frontier'],
            'events': by_item.get(iid, [])[-10:]})
    now_strip = {'running': [], 'ready': [], 'blocked': [], 'results_in': []}
    for iid in state.items:
        shown = view.item_state[iid]
        if shown == 'in_progress':
            now_strip['running'].append(iid)
        elif shown in ('ready', 'blocked'):
            now_strip[shown].append(iid)
        if view.results_in(iid):
            now_strip['results_in'].append(iid)
    order = {'in_progress': 0, 'no_job': 1, 'queued': 2}       # what runs first, what waits in the queue last
    now_strip['running'].sort(key=lambda iid: order[view.item_look[iid]])
    return keyed(view, {
        'plan': {name: state.plan[name] for name in ('id', 'version', 'title', 'doc', 'status', 'created_ts',
                                                     'created_by')},
        'now': view.now, 'queue': 'unreadable' if view.rows is None else 'ok',
        'inconsistent': view.inconsistent, 'counts': view.counts(state.items), 'looks': view.look_counts(state.items),
        'default_target': view.default_target(), 'phases': phases, 'items': items, 'now_strip': now_strip,
        'unplanned': [{'job': row['id'], 'name': row.get('name'), 'agent': row.get('agent'),
                       'status': row.get('status'), 'admitted_ts': row.get('admitted_ts')}
                      for row in view.unplanned],
        'who': view.who()})


def keyed(view: View, value):
    """``value`` with every ref's phase id replaced by its key (``{"phase": "ppo", "node": "start"}``: the
    snapshot's and the CLI's JSON form)."""
    if isinstance(value, dict):
        if isinstance(value.get('phase'), int) and 'node' in value and len(value) == 2:
            phase = view.state.phase(value['phase']) or view.state.removed_phases.get(value['phase'])
            return {'phase': phase['key'] if phase else value['phase'], 'node': value['node']}
        return {key: keyed(view, item) for key, item in value.items()}
    if isinstance(value, list):
        return [keyed(view, item) for item in value]
    return value


def _empty_target() -> dict:
    return {'left': 0, 'blockers': None, 'frontier': [], 'long_pole': {'refs': [], 'seconds': 0.0, 'unknown': 0,
                                                                        'text': ''},
            'eta_text': '', 'head': None, 'head_text': '', 'last_leg': None}


def document(con: sqlite3.Connection, states: list, rows: Optional[dict], now: float) -> dict:
    """The GUI's and the web view's whole dict (``DOCUMENT`` in docs/run-plan.md "The snapshot")."""
    active_links = linked_job_ids([state for state in states if state.plan['status'] == 'active'])
    plans = [snapshot(derive(state, rows, now, active_links), recent_events(con, state.plan['id']))
             for state in states]
    shown = {state.plan['id'] for state in states}
    others = [{'id': plan['id'], 'version': plan['version'], 'status': plan['status'], 'title': plan['title']}
              for plan in list_plans(con) if plan['id'] not in shown]
    return {'format': 1, 'now': now, 'error': None, 'plans': plans, 'others': others}


def error_document(message: str, now: float) -> dict:
    return {'format': 1, 'now': now, 'error': message, 'plans': [], 'others': []}


# ------------------------------------------------------------------------------------------------ the export

CHANGE_ACTIONS = ('plan-rename', 'plan-close', 'plan-reopen', 'phase-add', 'phase-remove', 'phase-move', 'cancel',
                  'reopen-item')


def _iso(ts: Optional[float], minutes: bool = False) -> str:
    if ts is None:
        return '?'
    return datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M' if minutes else '%Y-%m-%d')


def start_marker(version: str) -> str:
    return f"<!-- run-plan {version}: written by `triforce plan export`; edits inside are overwritten -->"


def end_marker(version: str) -> str:
    return f"<!-- run-plan {version} end -->"


def export_block(state: PlanState, events_: Iterable[dict]) -> str:
    """The Markdown block ``triforce plan export`` writes: rendered from the stored record and the graph alone (no
    queue, no clock), so the same record always gives the same bytes."""
    view = derive(state, None, 0.0)
    plan = state.plan
    lines = [start_marker(plan['version']), f"## Run plan {plan['version']}", '']
    counts = view.counts(state.items)
    lines.append(f"{plan['title']} · {plan['status']} · {len(state.items)} items: "
                 + ', '.join(f"{count} {STATE_WORDS[name]}" for name, count in counts.items() if count) + '.')
    if view.inconsistent:
        lines += ['', f"**{view.inconsistent}**"]
    for phase in state.phases:
        pstate = view.phase_state[phase['id']].replace('_', ', ')
        gate = [f"phase {state.phase(ident)['key']}" if kind == 'phase' and state.phase(ident)
                else f"#{ident}" for kind, ident in state.gates.get(phase['id'], [])]
        lines += ['', f"### {phase['position']}. {phase['key']}: {phase['title']} ({pstate})", '',
                  f"Gate: {', '.join(gate) or 'none'}.", '']
        items = state.phase_items(phase['id'])
        if not items:
            lines.append('- (no items yet)')
        for item in items:
            iid = item['id']
            shown = view.item_state[iid]
            words = STATE_WORDS[shown]
            if item['hold']:
                words = f"blocked: {item['hold']} (held by {item['hold_by']})"
            if item['state'] == 'done':
                words = f"done {_iso(item['ended_ts'])}: {item['done_note']}"
            if item['state'] == 'cancelled':
                words = f"cancelled {_iso(item['ended_ts'])}: {item['cancel_reason']}"
            marks = [mark['text'] for mark in view.marks[iid] if mark['mark'] in ('out_of_order', 'rests_on', 'anyway')]
            if item['state'] == 'done' and not view.finished(('i', iid)) and not marks:
                marks.append('not finished')
            who = ', '.join(part for part in (f"`{item['key']}`" if item['key'] else '', item['owner'] or '') if part)
            flags = ' '.join(flag for flag, on in (('closing', item['closing']), ('manual', item['manual'])) if on)
            line = f"- {ICON[shown]} #{iid} {item['title']}" + (f" ({who})" if who else '') + f": {words}"
            if marks:
                line += f" [{'; '.join(marks)}]"
            if flags:
                line += f" ({flags})"
            lines.append(line)
            deps = state.deps.get(iid, [])
            if deps:
                lines.append(f"  - after {', '.join(f'#{on}' for on in deps)}")
            links = [link for link in state.links.get(iid, []) if link['removed_ts'] is None]
            if links:
                lines.append('  - links: ' + '; '.join(
                    f"job #{link['value']} {link['job_name']}" if link['kind'] == 'job' else f"{link['kind']} {link['value']}"
                    for link in links))
    changes = [event for event in events_ if event['action'] in CHANGE_ACTIONS]
    lines += ['', '### Changes to the plan', '']
    if not changes:
        lines.append('- none')
    for event in changes:
        lines.append(f"- {_iso(event['ts'], minutes=True)} {event_text(event)}")
    lines.append(end_marker(plan['version']))
    return '\n'.join(lines) + '\n'


def place_block(text: str, block: str, names: Iterable[str]) -> tuple:
    """``text`` with ``block`` in place of the old block of any of ``names`` (the plan's current and former versions),
    or appended at its end: (new text, 'replaced' | 'appended')."""
    lines = text.splitlines(keepends=True)
    for name in names:
        start = next((index for index, line in enumerate(lines)
                      if line.startswith(f"<!-- run-plan {name}: written by")), None)
        if start is None:
            continue
        end = next((index for index in range(start, len(lines)) if lines[index].strip() == end_marker(name)), None)
        if end is None:
            raise PlanError(f"the block of {name} has a start marker but no end marker: fix the document by hand")
        return ''.join(lines[:start]) + block + ''.join(lines[end + 1:]), 'replaced'
    separator = '' if not text or text.endswith('\n\n') else ('\n' if text.endswith('\n') else '\n\n')
    return text + separator + block, 'appended'

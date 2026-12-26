"""The job queue's rules without processes (``triforce.jobqueue``, ``triforce.job``, ``triforce.jobs``): the line's
order and the places each lane gives, the queues' file (its parsing and every refusal, each field's effect, the
load gate with a made-up load, the last good configuration kept when the file is refused, jobs of older code in one
line with this code's, ``triforce job queues``), the rates refitted from the history and the calibration, the
overrun flag, the texts ``triforce job list`` and the GUI show, the parameters ``triforce job run`` requires or
refuses, which commands the queue measures, the tool side's reports, and a locked database waited out.  Real
wrappers waiting their turn are in ``test_job_queue.py``.  No test reads the machine's load average or queue."""

import json
import os
import re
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
from triforce import job, jobs, land, libraries

NOW = 1_800_000_000.0


@pytest.fixture(autouse=True)
def no_machine_load(tmp_path_factory, monkeypatch):
    """A load average nobody can read (a file that isn't there) unless a test makes one up: a load-gated queue a
    test doesn't mean to open stays closed, and no test reads the machine's."""
    monkeypatch.setenv(q.LOADAVG_ENV, str(tmp_path_factory.mktemp('load') / 'none'))


def row(job_id: int, estimate=None, status='queued', lane=q.JOBS_LANE, queued=NOW, express=0, place=None, **extra):
    return {'id': job_id, 'estimate': estimate, 'status': status, 'lane': lane, 'queued_ts': queued,
            'express': express, 'place': place, 'name': f'job{job_id}', 'kind': 'chain', **extra}


def ids(entries: list) -> list:
    return [entry['id'] for entry in entries]


def test_the_line_puts_short_jobs_first_and_a_long_one_moves_up_as_it_waits():
    short, long_ = row(1, estimate=60, queued=NOW), row(2, estimate=3600, queued=NOW)
    assert ids(q.line([long_, short], q.JOBS_LANE, NOW)) == [1, 2]
    old = row(3, estimate=3600, queued=NOW - 2 * 3600)          # waited twice its estimate: passes a fresh short one
    assert ids(q.line([short, old], q.JOBS_LANE, NOW)) == [3, 1]
    tie_a, tie_b = row(4, estimate=60, queued=NOW - 1), row(5, estimate=60, queued=NOW)
    assert ids(q.line([tie_b, tie_a], q.JOBS_LANE, NOW)) == [4, 5]


def test_the_tools_lane_is_first_come_first_served():
    jobs_ = [row(1, lane=q.TOOLS_LANE, queued=NOW), row(2, lane=q.TOOLS_LANE, queued=NOW - 5),
             row(3, estimate=1, queued=NOW - 100)]
    assert ids(q.line(jobs_, q.TOOLS_LANE, NOW)) == [2, 1]


def test_a_moved_job_goes_to_the_top_of_its_own_line_the_last_moved_first():
    """The owner's move (``move_to_top``): the moved jobs first, the one moved last first, then the line as always;
    in the jobs line and in the tools line alike; only the order changes (a long job moved to the top still takes no
    express place, and an express-sized job behind it still takes the free express place)."""
    short, middle, long_ = row(1, estimate=60), row(2, estimate=600), row(3, estimate=3600)
    assert ids(q.line([long_, middle, short], q.JOBS_LANE, NOW)) == [1, 2, 3]
    moved = {**long_, 'top_ts': NOW - 10}
    assert ids(q.line([moved, middle, short], q.JOBS_LANE, NOW)) == [3, 1, 2]
    later = {**middle, 'top_ts': NOW - 5}                               # two moved: the last moved first
    assert ids(q.line([moved, later, short], q.JOBS_LANE, NOW)) == [2, 3, 1]
    assert ids(q.line([{**moved, 'top_ts': None}, middle, short], q.JOBS_LANE, NOW)) == [1, 2, 3]   # undone
    ordered = q.line([moved, middle, short], q.JOBS_LANE, NOW)
    assert q.assign(ordered, ['express-1'], q.JOBS_LANE, closed=is_open) == {1: 'express-1'}   # the long one: not
    assert q.assign(ordered, ['regular-1', 'express-1'], q.JOBS_LANE, closed=is_open) == {3: 'regular-1',
                                                                                          1: 'express-1'}
    tools = [row(4, lane=q.TOOLS_LANE, queued=NOW - 30), row(5, lane=q.TOOLS_LANE, queued=NOW - 20),
             row(6, lane=q.TOOLS_LANE, queued=NOW - 10, top_ts=NOW)]
    assert ids(q.line(tools, q.TOOLS_LANE, NOW)) == [6, 4, 5]
    assert ids(q.line(tools + [moved], q.JOBS_LANE, NOW)) == [3]       # each line keeps its own jobs


def test_rows_never_moved_order_as_the_line_without_the_move():
    """A row without ``top_ts`` (none was moved) orders as the line does without the move's part, in both lines,
    over many made-up rows."""
    import random
    rng = random.Random(7)
    rows = [row(i, estimate=rng.choice([None, 30, 60, 600, 3600, 7200]), queued=NOW - rng.uniform(0, 9000),
                lane=rng.choice([q.JOBS_LANE, q.TOOLS_LANE])) for i in range(1, 60)]
    unmoved = [{key: value for key, value in job.items() if key != 'top_ts'} for job in rows]
    before_jobs = sorted((job for job in unmoved if job['lane'] == q.JOBS_LANE),
                         key=lambda job: (q.score(job, NOW), job['queued_ts'] or 0.0, job['id']))
    before_tools = sorted((job for job in unmoved if job['lane'] == q.TOOLS_LANE),
                          key=lambda job: (job['queued_ts'] or 0.0, job['id']))
    assert ids(q.line(unmoved, q.JOBS_LANE, NOW)) == ids(before_jobs)
    assert ids(q.line(unmoved, q.TOOLS_LANE, NOW)) == ids(before_tools)
    assert ids(q.line([{**job, 'top_ts': None} for job in unmoved], q.JOBS_LANE, NOW)) == ids(before_jobs)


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


def test_an_older_database_is_changed_by_a_join_alone_and_a_waiting_row_can_be_moved(tmp_path, monkeypatch):
    """A database made by older code (no ``top_ts``, ``moved_ts``, ``after``, ``after_ok``, ``ready_ts``, no
    ``history.moved``) with a job waiting in it: a connection of this code (``connect``) and a report
    (``reporter``) leave its schema as it is (a row reads None for a column it lacks, a report naming one is
    skipped, and the line is reckoned and shown: ``survey``, ``turn``), and a wrapper's join brings it up to this
    code's (``setup``), the row as it was.  A waiting job can be moved, and back; a job that isn't waiting can't, and
    the error says its status."""
    old = sqlite3.connect(tmp_path / q.DB_NAME)
    old_columns = {name: kind for name, kind in q._COLUMNS.items()     # pylint: disable=protected-access
                   if name not in ('top_ts', 'moved_ts', 'after', 'after_ok', 'ready_ts')}
    old.executescript(f"CREATE TABLE jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                      f"{', '.join(f'{name} {kind}' for name, kind in old_columns.items())});"
                      "CREATE TABLE history (job INTEGER, kind TEXT, work TEXT, estimate REAL, actual REAL, "
                      "status TEXT, finished_ts REAL);"
                      "CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT, ts REAL);"
                      "CREATE TABLE speed_samples (job INTEGER, ts REAL, steps REAL, sps REAL, mean REAL, "
                      "rollout REAL, rate REAL, load REAL, trainings INTEGER, others TEXT);")
    old.execute("INSERT INTO jobs (status, lane, estimate, queued_ts, name) VALUES ('queued', 'jobs', 600, ?, 'old')",
                (NOW - 60,))
    old.commit()
    old.close()

    def schema() -> list:
        look = sqlite3.connect(tmp_path / q.DB_NAME)
        try:
            return look.execute("SELECT type, name, sql FROM sqlite_master ORDER BY name").fetchall()
        finally:
            look.close()

    before = schema()
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(jobs.JOB_ID_ENV, '1')
    jobs._execute("UPDATE jobs SET ready_ts = 1 WHERE id = ?", (1,))     # pylint: disable=protected-access
    jobs._execute("UPDATE jobs SET subtask = 'reported' WHERE id = ?", (1,))  # pylint: disable=protected-access
    assert q.reporter(tmp_path / 'none') is None and not (tmp_path / 'none').exists()
    con = q.connect(tmp_path)
    try:
        (old_row,) = q.read_jobs(con)
        assert old_row['after'] is None and old_row['ready_ts'] is None and old_row['subtask'] == 'reported'
        assert schema() == before
        held = q.take_lock(q.lock_path(tmp_path, f"job-{old_row['id']}"))       # its wrapper, waiting
        try:
            with q.transaction(con):
                assert q.turn(con, tmp_path, old_row['id'], NOW).place == 'regular-1'
                assert 'the jobs line, in the order it starts:' in q.survey(con, tmp_path, NOW).lines(NOW)
        finally:
            os.close(held)
        assert schema() == before
        q.setup(con)                                    # a wrapper's join
        assert {'top_ts', 'moved_ts', 'after', 'after_ok', 'ready_ts'} <= {r['name'] for r in
                                                                          con.execute('PRAGMA table_info(jobs)')}
        assert 'moved' in {r['name'] for r in con.execute('PRAGMA table_info(history)')}
        assert q.read_jobs(con)[0]['ready_ts'] is None
        new = con.execute("INSERT INTO jobs (status, lane, estimate, queued_ts, name) "
                          "VALUES ('queued', 'jobs', 3600, ?, 'new')", (NOW,)).lastrowid
        assert ids(q.line(q.read_jobs(con), q.JOBS_LANE, NOW)) == [old_row['id'], new]
        moved = q.move_to_top(con, new, now=NOW)
        assert (moved['top_ts'], moved['moved_ts']) == (NOW, NOW)
        assert ids(q.line(q.read_jobs(con), q.JOBS_LANE, NOW)) == [new, old_row['id']]
        assert q.MOVED_MARK in q.tags(q.read_jobs(con, 'id = ?', (new,))[0], NOW, 1)
        back = q.move_to_top(con, new, undo=True, now=NOW + 1)
        assert back['top_ts'] is None and back['moved_ts'] == NOW     # the record keeps that it was moved
        assert ids(q.line(q.read_jobs(con), q.JOBS_LANE, NOW)) == [old_row['id'], new]
        assert q.move_to_top(con, old_row['id'], now=NOW)['top_ts'] == NOW
        q.update(con, new, status='running', place='regular-1')
        with pytest.raises(q.MoveError, match=f'job #{new} is running, not waiting'):
            q.move_to_top(con, new, now=NOW)
        with pytest.raises(q.MoveError, match='not in the queue'):
            q.move_to_top(con, 999, now=NOW)
    finally:
        con.close()


def test_places_regular_express_and_tools():
    long_, short, asked = row(1, estimate=3600), row(2, estimate=60), row(3, estimate=7200, express=1)
    free = ['regular-1', 'regular-2', 'express-1']
    assert q.assign([short, long_], free, q.JOBS_LANE, closed=is_open) == {2: 'express-1', 1: 'regular-1'}
    assert q.assign([long_], ['express-1'], q.JOBS_LANE, closed=is_open) == {}     # a long job never takes express
    assert q.assign([asked], ['express-1'], q.JOBS_LANE, closed=is_open) == {3: 'express-1'}  # --express asks for it
    assert q.assign([short], ['regular-2'], q.JOBS_LANE, closed=is_open) == {2: 'regular-2'}  # a regular one too
    assert q.assign([short], ['express-1'], q.JOBS_LANE) == {}       # no gate to ask: the busy load's queue is shut
    tools = [row(i, lane=q.TOOLS_LANE) for i in (4, 5, 6)]
    assert q.assign(tools, ['tools-1', 'tools-2'], q.TOOLS_LANE, closed=is_open) == {4: 'tools-1'}  # one a minute
    assert q.assign(tools, ['regular-1'], q.TOOLS_LANE, closed=is_open) == {}


def new(job_id: int, **fields) -> dict:
    """A row of the jobs line."""
    return row(job_id, **fields)


def config(text: str) -> q.Config:
    return q.parse_config(text)


def default_without(name: str) -> str:
    """The default file with one queue's entry taken out."""
    return '\n\n'.join(block for block in q.DEFAULT_TEXT.split('\n\n') if not block.startswith(f'- name: {name}\n'))


def is_open(_queue, _job=None) -> None:
    return None


def is_closed(queue, _job=None) -> str:
    return f'load 22.4 above {queue.load_line():g}'


TOOLS = '- name: tools\n  max-parallel: 2\n'


def test_the_default_file_is_yaml_and_holds_the_owners_queues_and_the_machines_rules():
    """The owner, Nov 24: "I like our old queues just fine (2 instead of 3 with an express lane) but maybe also an
    optional 1 queue when load average is at or below 15"; Dec 18: the machine's rules in an entry without a name,
    their defaults those of a file without it (his of Dec 9).  The file ``--init`` writes is YAML (PyYAML reads the
    same values the queue's own reader does), and taking the spare queue out leaves the queues of Nov 23."""
    import yaml
    express, regular = q.Queue('express', 1, 600.0, busy_load=45.0), q.Queue('regular', 2)
    spare, tools = q.Queue('spare', 1, None, 15.0, busy_load=45.0), q.Queue('tools', 2, busy_load=45.0)
    assert q.DEFAULT_QUEUES == (express, regular, spare, tools)
    assert q.DEFAULT_CONFIG.rules == q.Rules(max_trainings=2, busy_load=45.0, max_suites=1)
    assert [queue.places for queue in q.DEFAULT_QUEUES] == [('express-1',), ('regular-1', 'regular-2'), ('spare-1',),
                                                            ('tools-1', 'tools-2')]
    assert [queue.open for queue in q.DEFAULT_QUEUES] == [False, True, False, False]
    assert q.parse_config(default_without('spare')).queues == (express, regular, tools)
    owners = '\n\n'.join(block for block in q.DEFAULT_TEXT.split('\n\n') if not block.startswith('- max-trainings'))
    assert q.parse_config(owners).queues == q.DEFAULT_QUEUES and q.parse_config(owners).rules == q.Rules()
    assert q.parse_config(owners.replace('- name: tools', '- busy-load: 30\n  max-trainings: 1\n\n- name: tools')
                          ).rules == q.Rules(max_trainings=1, busy_load=30.0)
    for text in (q.DEFAULT_TEXT, default_without('spare'),
                 "# queues\n-\n  name: 'regular'   # quoted\n  max-parallel: 2\n- name: \"tools\"\n  max-parallel: 1\n",
                 "  - name: regular\n    max-parallel: 3\n    load-average-max: 12.5\n  - name: tools\n"
                 "    max-parallel: 1\n"):
        ours = [{key: value for key, (_, value) in entry.items()} for _, entry in q.read_entries(text)]
        assert yaml.safe_load(text) == ours


@pytest.mark.parametrize('text, message', [
    ('', r"^no queues"),
    ('# nothing but a comment\n', r"^no queues"),
    ('queues:\n  - name: regular\n', r"^line 1: 'queues:': the file is a list of queues, each one starting '- name"),
    ('- {name: regular, max-parallel: 2}\n', r"^line 1: .*one key a line"),
    ('- name: regular\n  max-parallel: [2]\n', r"^line 2: max-parallel: a plain value"),
    ('- name: regular\n\tmax-parallel: 2\n', r"^line 2: a tab in the indent"),
    ('  - name: regular\n- name: tools\n', r"^line 2: this '-' is at column 1, the list's others at 3"),
    ('- name: regular\n   max-parallel: 2\n', r"^line 2: indented to column 4, the queue's other keys to 3"),
    ('- name: regular\n  max-parallel 2\n', r"^line 2: 'max-parallel 2' is not 'key: value'"),
    ('- name: regular\n  max-parallel:\n', r"^line 2: max-parallel has no value"),
    ('- name: regular\n  max-parallel: 2\n  max-parallel: 3\n',
     r"^line 3: max-parallel twice in one queue \(first on line 2\)"),
    ('- name: regular\n  max_parallel: 2\n' + TOOLS,
     r"^line 2: unknown key 'max_parallel': a queue's keys are name, max-parallel, max-job-length, load-average-max, "
     r"start-every; the machine's \(in the entry without a name\) max-trainings, busy-load, max-suites$"),
    ('- max-parallel: 2\n' + TOOLS, r"^line 1: a queue without a name"),
    ('- name: Regular\n  max-parallel: 2\n' + TOOLS, r"^line 1: name 'Regular': lower-case letters, digits and _"),
    ('- name: job\n  max-parallel: 2\n' + TOOLS, r"^line 1: name 'job': .*none of job, true"),
    ('- name: regular\n  max-parallel: 2\n- name: regular\n  max-parallel: 1\n' + TOOLS,
     r"^line 3: a second queue named regular \(the first on line 1\)"),
    ('- name: regular\n' + TOOLS, r"^line 1: queue regular has no max-parallel \(1 to 4\)"),
    ('- name: regular\n  max-parallel: 0\n' + TOOLS,
     r"^line 2: max-parallel 0 for queue regular: a whole number from 1 to 4$"),
    ('- name: regular\n  max-parallel: 5\n' + TOOLS, r"^line 2: max-parallel 5 for queue regular: .* 1 to 4$"),
    ('- name: regular\n  max-parallel: 2.5\n' + TOOLS, r"^line 2: max-parallel 2.5 for queue regular"),
    ('- name: regular\n  max-parallel: 2\n- name: express\n  max-parallel: 1\n  max-job-length: 600\n' + TOOLS,
     r"^line 5: max-job-length 600 for queue express: a duration from 1 minute to 24 hours with its unit"),
    ('- name: regular\n  max-parallel: 2\n- name: express\n  max-parallel: 1\n  max-job-length: 30s\n' + TOOLS,
     r"^line 5: max-job-length 30s for queue express: a duration from 1 minute to 24 hours"),
    ('- name: regular\n  max-parallel: 2\n- name: express\n  max-parallel: 1\n  max-job-length: 25h\n' + TOOLS,
     r"^line 5: max-job-length 25h"),
    ('- name: regular\n  max-parallel: 2\n- name: spare\n  max-parallel: 1\n  load-average-max: 0.5\n' + TOOLS,
     r"^line 5: load-average-max 0.5 for queue spare: a number from 1 to 60 \(3 x the machine's 20 threads\)$"),
    ('- name: regular\n  max-parallel: 2\n- name: spare\n  max-parallel: 1\n  load-average-max: 61\n' + TOOLS,
     r"^line 5: load-average-max 61 for queue spare: a number from 1 to 60"),
    ('- name: regular\n  max-parallel: 2\n- name: spare\n  max-parallel: 1\n  load-average-max: high\n' + TOOLS,
     r"^line 5: load-average-max high for queue spare"),
    ('- name: regular\n  max-parallel: 2\n', r"^no queue named tools: the builds and test suites run there"),
    ('- name: regular\n  max-parallel: 2\n- name: tools\n  max-parallel: 2\n  load-average-max: 10\n',
     r"^line 3: queue tools takes name and max-parallel only"),
    ('- name: express\n  max-parallel: 1\n  max-job-length: 10m\n- name: spare\n  max-parallel: 1\n'
     '  load-average-max: 15\n' + TOOLS,
     r"^every queue but tools has max-job-length or load-average-max: one at least"),
    ('- name: regular\n  max-parallel: 2\n- name: spare\n  max-parallel: 2\n  start-every: 5s\n' + TOOLS,
     r"^line 5: start-every 5s for queue spare: a duration from 10 seconds to 1 hour with its unit"),
    ('- name: regular\n  max-parallel: 2\n- name: spare\n  max-parallel: 2\n  start-every: 60\n' + TOOLS,
     r"^line 5: start-every 60 for queue spare: a duration"),
    ('- name: regular\n  max-parallel: 2\n- name: tools\n  max-parallel: 2\n  start-every: 1m\n',
     r"^line 3: queue tools takes name and max-parallel only"),
    ('- name: regular\n  max-parallel: 4\n- name: express\n  max-parallel: 3\n' + TOOLS,
     r"^9 places in all \(the max-parallel added up\): at most 8$"),
    ('- name: regular\n  max-parallel: 2\n  max-trainings: 2\n' + TOOLS,
     r"^line 3: max-trainings is the machine's, not a queue's: it goes in the entry without a name"),
    ('- name: regular\n  max-parallel: 2\n' + TOOLS + '- max-trainings: 2\n  max-parallel: 2\n',
     r"^line 6: max-parallel in the entry without a name: it holds the machine's keys only"),
    ('- name: regular\n  max-parallel: 2\n' + TOOLS + '- max-trainings: 2\n- busy-load: 30\n',
     r"^line 6: a second entry without a name \(the first on line 5\)"),
    ('- name: regular\n  max-parallel: 2\n' + TOOLS + '- max-trainings: 0\n',
     r"^line 5: max-trainings 0: a whole number from 1 to 4$"),
    ('- name: regular\n  max-parallel: 2\n' + TOOLS + '- max-suites: 5\n',
     r"^line 5: max-suites 5: a whole number from 1 to 4$"),
    ('- name: regular\n  max-parallel: 2\n' + TOOLS + '- busy-load: 0.5\n',
     r"^line 5: busy-load 0.5: a number from 1 to 60"),
    ('- max-trainings: 2\n', r"^no queues"),
    ('- name: regular\n  max-parallel: 2\n' + TOOLS + '-\n', r"^line 5: a queue without a name"),
])
def test_a_file_breaking_a_rule_is_refused_naming_the_line_the_key_and_what_is_allowed(text, message):
    with pytest.raises(q.ConfigError, match=message):
        q.parse_config(text)


def test_each_field_decides_which_job_starts():
    """``max-parallel``: that many places; ``max-job-length``: only a job estimated at or under it, or run with
    ``--express``; ``load-average-max``: no place while the load is above its line; and a job tries the queues in
    the file's order, the tools queue taking the builds and suites only."""
    three = config('- name: regular\n  max-parallel: 3\n' + TOOLS)
    longs = [new(i, estimate=3600) for i in (1, 2, 3, 4)]
    assert q.assign(longs, ['regular-1', 'regular-2', 'regular-3'], q.JOBS_LANE, three) == {
        1: 'regular-1', 2: 'regular-2', 3: 'regular-3'}
    long_express = config('- name: express\n  max-parallel: 1\n  max-job-length: 20m\n- name: regular\n'
                          '  max-parallel: 2\n' + TOOLS)
    free = ['express-1', 'regular-1', 'regular-2']
    assert q.assign([new(1, estimate=1200)], free, q.JOBS_LANE, long_express, is_open) == {1: 'express-1'}   # at it
    assert q.assign([new(1, estimate=1201)], free, q.JOBS_LANE, long_express, is_open) == {1: 'regular-1'}   # over it
    assert q.assign([new(1, estimate=7200, express=1)], free, q.JOBS_LANE, long_express, is_open) == {1: 'express-1'}
    assert q.assign([new(1)], free, q.JOBS_LANE, long_express, is_open) == {1: 'regular-1'}   # no estimate, no flag
    assert q.assign([new(1, estimate=3600)], ['express-1'], q.JOBS_LANE, long_express, is_open) == {}
    regular_first = config('- name: regular\n  max-parallel: 2\n- name: express\n  max-parallel: 1\n'
                           '  max-job-length: 10m\n' + TOOLS)
    assert q.assign([new(1, estimate=60)], free, q.JOBS_LANE, regular_first, is_open) == {1: 'regular-1'}  # order
    assert q.assign([new(1, estimate=60)], free, q.JOBS_LANE, q.DEFAULT_CONFIG, is_open) == {1: 'express-1'}
    spare = ['spare-1']
    assert q.assign([new(1, estimate=3600)], spare, q.JOBS_LANE, q.DEFAULT_CONFIG, is_open) == {1: 'spare-1'}
    assert q.assign([new(1, estimate=3600)], spare, q.JOBS_LANE, q.DEFAULT_CONFIG, is_closed) == {}
    assert q.assign([new(1, estimate=3600)], spare, q.JOBS_LANE, q.DEFAULT_CONFIG) == {}     # no reading: closed
    assert q.assign([new(1, estimate=60)], spare, q.JOBS_LANE, q.DEFAULT_CONFIG, is_open) == {1: 'spare-1'}
    assert q.assign([new(1, estimate=60), new(2, estimate=3600)], ['regular-2', 'spare-1'], q.JOBS_LANE,
                    q.DEFAULT_CONFIG, is_closed) == {1: 'regular-2'}
    builds = [new(i, lane=q.TOOLS_LANE) for i in (5, 6)]
    one_tool = config('- name: regular\n  max-parallel: 2\n- name: tools\n  max-parallel: 1\n')
    assert q.assign(builds, ['tools-1', 'tools-2'], q.TOOLS_LANE, one_tool, is_open) == {5: 'tools-1'}
    assert q.assign(builds, ['regular-1'], q.TOOLS_LANE, one_tool, is_open) == {}
    assert q.assign([new(1, estimate=60)], ['tools-1'], q.JOBS_LANE, one_tool, is_open) == {}


SPARE_TWO = ('- name: express\n  max-parallel: 2\n  max-job-length: 10m\n- name: regular\n  max-parallel: 2\n'
             '- name: spare\n  max-parallel: 2\n  load-average-max: 15\n  start-every: 1m\n' + TOOLS)


def test_a_cooldown_queue_starts_one_job_a_decision_and_the_busy_queues_one_in_all():
    """The owner, Dec 8: two spare places must not both start off one low load reading ("There needs to be a
    cooldown"): with ``start-every`` one long job takes a spare place, the next waits.  Dec 18: the queues the busy
    load holds (express, spare, tools) start one job in all a decision, cooldown or not (``Gate``: one a minute),
    and a training is held by neither but a queue's own cooldown."""
    two = config(SPARE_TWO)
    spare = [queue for queue in two.queues if queue.name == 'spare'][0]
    assert spare.start_every == 60.0 and spare.terms().endswith('; one start every 1 minute')
    longs = [new(1, estimate=3600), new(2, estimate=3600)]
    assert q.assign(longs, ['spare-1', 'spare-2'], q.JOBS_LANE, two, is_open) == {1: 'spare-1'}
    assert q.assign(longs, ['spare-1', 'spare-2', 'regular-1'], q.JOBS_LANE, two, is_open) == {
        1: 'regular-1', 2: 'spare-1'}
    no_cooldown = config(SPARE_TWO.replace('  start-every: 1m\n', ''))
    assert q.assign(longs, ['spare-1', 'spare-2'], q.JOBS_LANE, no_cooldown, is_open) == {1: 'spare-1'}
    express = [new(3, estimate=60), new(4, estimate=60)]
    assert q.assign(express, ['express-1', 'express-2'], q.JOBS_LANE, two, is_open) == {3: 'express-1'}
    trainings = [new(5, estimate=3600, kind='train'), new(6, estimate=3600, kind='train')]
    assert q.assign(trainings, ['spare-1', 'spare-2'], q.JOBS_LANE, no_cooldown, is_open) == {5: 'spare-1',
                                                                                             6: 'spare-2'}
    assert q.assign(trainings, ['spare-1', 'spare-2'], q.JOBS_LANE, two, is_open) == {5: 'spare-1'}


def training(job_id: int, **fields) -> dict:
    return row(job_id, estimate=4 * 3600, kind=q.TRAINING_KIND, **fields)


def running_in(place: str, job_id: int, kind: str = 'chain') -> dict:
    return row(job_id, status='running', place=place, kind=kind)


def test_a_waiting_training_takes_a_freed_place_before_any_read():
    """Dec 18 (stage 1 and PPO lost about an hour each): when a place a training may take frees, the training
    waiting goes first, whatever the reads' scores; a short read still takes the express place it can't."""
    read, short = row(1, estimate=1800, queued=NOW - 7200), row(2, estimate=120)
    wait = training(3, queued=NOW)
    ordered = q.line([read, short, wait], q.JOBS_LANE, NOW)
    assert ids(ordered) == [3, 1, 2]                         # the training first, then the line as always
    running = [running_in('spare-1', 10, 'train'), running_in('regular-1', 11)]
    assert q.assign(ordered, ['regular-2'], q.JOBS_LANE, q.DEFAULT_CONFIG, is_open, running) == {3: 'regular-2'}
    assert q.assign(ordered, ['regular-2', 'express-1'], q.JOBS_LANE, q.DEFAULT_CONFIG, is_open, running) == {
        3: 'regular-2', 2: 'express-1'}
    moved = {**read, 'top_ts': NOW}                           # the owner's move still comes first of all
    assert ids(q.line([moved, short, wait], q.JOBS_LANE, NOW)) == [1, 3, 2]


def test_the_training_cap_holds_even_when_spare_opens():
    """The spare place started goriya as a third training beside two (Dec 18): at most ``max-trainings`` run, in any
    places; a training over it waits for a slot and says so, and the places go to the jobs behind it."""
    running = [running_in('regular-1', 10, 'train'), running_in('spare-1', 11, 'train')]
    third, read = training(1), row(2, estimate=3600)
    ordered = q.line([third, read], q.JOBS_LANE, NOW)
    assert q.assign(ordered, ['regular-2'], q.JOBS_LANE, q.DEFAULT_CONFIG, is_open, running) == {2: 'regular-2'}
    assert q.waits_for(third, q.DEFAULT_CONFIG, ['regular-2'], is_open, None, running) == (
        'waits for a training slot (2 of 2 trainings running: #10, #11)', 'training slot')
    two_regular = [running_in('regular-1', 10, 'train'), running_in('regular-2', 11, 'train')]
    assert q.assign(ordered, ['spare-1'], q.JOBS_LANE, q.DEFAULT_CONFIG, is_open, two_regular) == {2: 'spare-1'}
    one = config(q.DEFAULT_TEXT.replace('max-trainings: 2', 'max-trainings: 1'))
    assert q.assign(ordered, ['spare-1', 'regular-2'], q.JOBS_LANE, one, is_open, running[:1]) == {2: 'regular-2'}
    assert q.assign([training(1), training(2)], ['spare-1', 'regular-1', 'regular-2'], q.JOBS_LANE,
                    q.DEFAULT_CONFIG, is_open) == {1: 'spare-1', 2: 'regular-1'}    # two in one decision, no third


def at_load(value: float):
    """A gate at a made-up load: closed to a job above its load line (``Queue.load_line``: none for a training)."""
    def closed(queue, job=None):
        line = queue.load_line(q.is_training(job or {}))
        return None if line is None or value <= line else f'load {value:.1f} above {line:g}'
    return closed


def test_trainings_take_spare_first_and_never_the_last_regular_place_so_a_long_read_always_runs():
    """The design review (Dec 18): with trainings in both regular places and spare closed to reads at load 15, every
    long read waited for the whole training backlog.  A training tries spare before regular and never takes the last
    regular place without a training: under the owner's file, at load 35, a line of four trainings and two
    40-minute reads starts two trainings and one read, and when a training ends the next training and still one
    read."""
    trainings = [training(i, queued=NOW - 10 + i) for i in (1, 2, 3, 4)]
    reads = [row(5, estimate=2400), row(6, estimate=2400)]
    free = ['express-1', 'regular-1', 'regular-2', 'spare-1']
    load_35 = at_load(35.0)
    ordered = q.line([*trainings, *reads], q.JOBS_LANE, NOW)
    taken = q.assign(ordered, free, q.JOBS_LANE, q.DEFAULT_CONFIG, load_35)
    assert taken == {1: 'spare-1', 2: 'regular-1', 5: 'regular-2'}
    running = [{**job, 'status': 'running', 'place': taken[job['id']]} for job in ordered if job['id'] in taken]
    rest = [job for job in ordered if job['id'] not in taken]
    after = [job for job in running if job['id'] != 2]                       # training 2 ends: regular-1 frees
    assert q.assign(rest, ['regular-1', 'express-1'], q.JOBS_LANE, q.DEFAULT_CONFIG, load_35, after) == {
        3: 'regular-1'}
    in_spare = [running_in('spare-1', 7), running_in('regular-1', 8, 'train')]     # a read took spare when idle
    assert q.assign([training(9)], ['regular-2'], q.JOBS_LANE, q.DEFAULT_CONFIG, load_35, in_spare) == {}
    assert q.waits_for(training(9), q.DEFAULT_CONFIG, ['regular-2'], load_35, None, in_spare) == (
        'waits for a place in spare (1 of 1 running); regular keeps its last place without a training for the other '
        'jobs', None)
    assert q.DEFAULT_CONFIG.training_places() == 2
    no_spare = config(default_without('spare'))
    assert (no_spare.training_places(), no_spare.max_trainings) == (1, 1)          # one regular place stays
    assert q.assign([training(1), training(2)], ['regular-1', 'regular-2'], q.JOBS_LANE, no_spare, is_open) == {
        1: 'regular-1'}


def test_the_busy_load_holds_tools_express_and_spare_but_not_a_training():
    """Dec 18 (two suites beside two trainings took the load past 100): above ``busy-load`` no job but a training
    starts in tools or a queue with a limit; regular (neither limit) still starts any job; a training starts at any
    load, spare's own line of 15 included."""
    by_queue = {queue.name: queue for queue in q.DEFAULT_QUEUES}
    assert [queue.load_line() for queue in q.DEFAULT_QUEUES] == [45.0, None, 15.0, 45.0]
    assert [queue.load_line(True) for queue in q.DEFAULT_QUEUES] == [None, None, None, None]
    assert by_queue['express'].terms() == ('jobs of 10 minutes or less, or --express (stopped at 10 minutes); a '
                                           'training at any load, another job only while the load average is at or '
                                           'under 45')
    assert by_queue['tools'].terms() == 'builds and test suites, only while the load average is at or under 45'
    assert by_queue['regular'].terms() == 'any job at any load'
    at_52 = at_load(52.0)
    short, long_, build = row(1, estimate=120), row(2, estimate=3600), row(3, lane=q.TOOLS_LANE)
    free = ['express-1', 'spare-1', 'regular-2']
    assert q.assign([short], ['express-1', 'spare-1'], q.JOBS_LANE, q.DEFAULT_CONFIG, at_52) == {}
    assert q.assign([short], free, q.JOBS_LANE, q.DEFAULT_CONFIG, at_52) == {1: 'regular-2'}
    assert q.assign([long_], ['spare-1'], q.JOBS_LANE, q.DEFAULT_CONFIG, at_52) == {}
    assert q.assign([build], ['tools-1'], q.TOOLS_LANE, q.DEFAULT_CONFIG, at_52) == {}
    assert q.assign([training(4)], ['spare-1'], q.JOBS_LANE, q.DEFAULT_CONFIG, at_52) == {4: 'spare-1'}
    assert q.waits_for(short, q.DEFAULT_CONFIG, ['express-1', 'spare-1'], at_52) == (
        'waits for a place in regular (2 of 2 running); express is closed: load 52.0 above 45; spare is closed: load '
        '52.0 above 15', 'load')
    smaller = config(q.DEFAULT_TEXT.replace('busy-load: 45', 'busy-load: 30'))
    assert [queue.load_line() for queue in smaller.queues] == [30.0, None, 15.0, 30.0]


def test_one_full_suite_at_a_time_and_a_build_beside_it():
    """Dec 18: two `pytest -n 8` suites with cargo took the load past 100.  A suite (kind ``suite``) waits while
    ``max-suites`` run; a build behind it still takes the other tools place."""
    suite, build = row(1, lane=q.TOOLS_LANE, kind=q.SUITE_KIND), row(2, lane=q.TOOLS_LANE, kind='build')
    running = [{**row(9, lane=q.TOOLS_LANE, kind=q.SUITE_KIND), 'status': 'running', 'place': 'tools-1'}]
    assert q.assign([suite, build], ['tools-2'], q.TOOLS_LANE, q.DEFAULT_CONFIG, is_open, running) == {2: 'tools-2'}
    assert q.waits_for(suite, q.DEFAULT_CONFIG, ['tools-2'], is_open, None, running) == (
        'waits for a full suite slot (1 of 1 full suites running: #9)', 'suite slot')
    two = config(q.DEFAULT_TEXT.replace('max-suites: 1', 'max-suites: 2'))
    assert q.assign([suite], ['tools-2'], q.TOOLS_LANE, two, is_open, running) == {1: 'tools-2'}


def test_an_express_job_is_stopped_at_the_length_only_when_it_took_the_place_by_the_flag():
    """Dec 18 (a 40-minute ``--express`` job held the only express place): a job that takes a place with a
    max-job-length by ``--express`` alone (estimated over the length, or not at all) is stopped at the length; one
    estimated within it, or in a place without a length, never."""
    express, regular = q.DEFAULT_QUEUES[0], q.DEFAULT_QUEUES[1]
    assert express.stops({'express': 1, 'estimate': 2400.0}) == 600.0
    assert express.stops({'express': 1, 'estimate': None}) == 600.0
    assert express.stops({'express': 1, 'estimate': 300.0}) is None
    assert express.stops({'express': 0, 'estimate': 2400.0}) is None
    assert regular.stops({'express': 1, 'estimate': 2400.0}) is None
    flagged = row(1, estimate=2400, express=1, status='running', place='express-1', admitted_ts=NOW - 60)
    assert q.tags(flagged, NOW) == 'RUNNING express 1m of ~40m  stops at 10m (--express)'
    assert q.tags({**flagged, 'place': 'regular-1'}, NOW) == 'RUNNING regular 1m of ~40m'


class Queue:
    """A queue folder of the test's own: rows inserted as ``triforce job`` writes them, each live one's job lock
    held (its wrapper is there), and a made-up load average (``$TRIFORCE_LOADAVG``)."""

    def __init__(self, folder: Path, monkeypatch):
        self.folder = folder
        self.con = q.connect(folder)
        self.fds: dict = {}
        self.load = folder / 'loadavg'
        monkeypatch.setenv(q.LOADAVG_ENV, str(self.load))
        self.reads = 0
        real = q.read_load

        def counted():
            self.reads += 1
            return real()
        monkeypatch.setattr(q, 'read_load', counted)

    def set_load(self, value: float):
        self.load.write_text(f'{value:.2f} 1.00 1.00 2/900 4242\n', encoding='utf-8')

    def insert(self, **fields) -> int:
        fields = {'lane': q.JOBS_LANE, 'queued_ts': NOW, **fields}
        cursor = self.con.execute(f"INSERT INTO jobs ({', '.join(fields)}) VALUES ({', '.join('?' * len(fields))})",
                                  tuple(fields.values()))
        self.fds[cursor.lastrowid] = q.take_lock(q.lock_path(self.folder, f'job-{cursor.lastrowid}'))
        return cursor.lastrowid

    def turn(self, job_id: int, now: float, con=None) -> q.Turn:
        con = con or self.con
        with q.transaction(con):
            return q.turn(con, self.folder, job_id, now)

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.con.close()


@pytest.fixture
def queue(tmp_path, monkeypatch):
    line = Queue(tmp_path, monkeypatch)
    yield line
    line.close()


def test_the_load_gate_opens_at_or_under_its_line_reads_once_a_minute_and_shares_the_reading(queue):
    """The owner, Nov 24: "if we are under 20 max load average, we let those jobs run in the queue, and when we go
    above that amount we let the work finish but don't re-allow more work until the load average is below that line
    again, check on a 1 min cadence".  The default's spare place (load-average-max 15), two long jobs in the regular
    places: closed above 15 (and says so), the reading taken once a minute and shared by every wrapper, open again
    at 15, the job that took it left running when the load climbs."""
    for place in ('regular-1', 'regular-2'):
        queue.insert(status='running', place=place, estimate=3600)
    waiting = queue.insert(status='queued', estimate=3600)
    queue.set_load(22.4)
    current = queue.turn(waiting, NOW)
    assert current.place is None and queue.reads == 1
    assert current.reason(q.read_jobs(queue.con, 'id = ?', (waiting,))[0]).startswith(
        'waits for a place in regular (2 of 2 running); spare is closed: load 22.4 above 15; estimated 1 hour; '
        '2 jobs are running (#1 ')
    queue.set_load(15.0)
    assert queue.turn(waiting, NOW + 30).place is None and queue.reads == 1         # the reading of NOW still holds
    other = q.connect(queue.folder)                                                  # another wrapper: the same one
    try:
        assert queue.turn(waiting, NOW + 59, other).place is None and queue.reads == 1
        assert queue.turn(waiting, NOW + 60, other).place == 'spare-1' and queue.reads == 2     # at the line: open
    finally:
        other.close()
    q.update(queue.con, waiting, status='running', place='spare-1', admitted_ts=NOW + 60)
    after = queue.insert(status='queued', estimate=3600, queued_ts=NOW + 61)
    queue.set_load(30.0)
    assert queue.turn(after, NOW + 119).place is None and queue.reads == 2
    assert queue.turn(after, NOW + 121).place is None and queue.reads == 3
    assert q.read_jobs(queue.con, 'id = ?', (waiting,))[0]['status'] == 'running'   # the work above the line goes on
    q.update(queue.con, waiting, status='completed', place='spare-1', finished_ts=NOW + 130)
    assert queue.turn(after, NOW + 140).place is None                                 # free, but closed: load 30
    queue.set_load(14.0)
    assert queue.turn(after, NOW + 182).place == 'spare-1' and queue.reads == 4


def test_the_cooldown_holds_a_queue_for_its_time_after_a_start(queue):
    """``start-every: 1m`` on two spare places under a low load: the first long job starts at once, the second
    waits and says why until a minute after the first was admitted, then starts in the second place."""
    q.config_path(queue.folder).write_text(SPARE_TWO, encoding='utf-8')
    for place in ('regular-1', 'regular-2'):
        queue.insert(status='running', place=place, estimate=3600)
    queue.set_load(3.0)
    first = queue.insert(status='queued', estimate=3600)
    second = queue.insert(status='queued', estimate=3600, queued_ts=NOW + 1)
    assert queue.turn(first, NOW).place == 'spare-1'
    q.update(queue.con, first, status='running', place='spare-1', admitted_ts=NOW)
    held = queue.turn(second, NOW + 30)
    assert held.place is None
    assert 'spare is closed: one start every 1 minute: the last 30 seconds ago' in held.reason(
        q.read_jobs(queue.con, 'id = ?', (second,))[0])
    assert queue.turn(second, NOW + 59).place is None
    assert queue.turn(second, NOW + 60).place == 'spare-2'


def test_a_file_that_cant_be_read_or_is_refused_keeps_the_configuration_last_in_force_and_says_why(queue):
    """An edit counts at the next turn; a file that breaks a rule (or can't be read) is ignored: every wrapper keeps
    the configuration last in force (kept in the database, so a wrapper that started after the edit keeps the same),
    the default when there was none, and the waiting jobs, ``triforce job list`` and ``triforce job queues`` say
    so.  Never fatal, never wider."""
    path = q.config_path(queue.folder)
    for place in ('regular-1', 'regular-2'):
        queue.insert(status='running', place=place, estimate=3600)
    waiting = queue.insert(status='queued', estimate=3600)
    queue.set_load(30.0)
    assert queue.turn(waiting, NOW).place is None
    three = '- name: regular\n  max-parallel: 3\n' + TOOLS
    path.write_text(three, encoding='utf-8')
    with q.transaction(queue.con):
        assert q.load_config(queue.folder, queue.con).source == 'file'
    path.write_text('- name: regular\n  max-parallel: 9\n' + TOOLS, encoding='utf-8')
    current = queue.turn(waiting, NOW + 1)
    assert current.place == 'regular-3'                                       # the last good file: three places
    warning = (f"{path} is ignored (line 2: max-parallel 9 for queue regular: a whole number from 1 to 4): the "
               f"configuration last in force stays")
    assert current.ignored == warning
    assert current.reason(q.read_jobs(queue.con, 'id = ?', (waiting,))[0]).endswith(warning)
    later = q.connect(queue.folder)                                           # a wrapper that starts now
    try:
        with q.transaction(later):
            kept = q.load_config(queue.folder, later)
        assert (kept.source, kept.queues, kept.warning()) == ('last good', q.parse_config(three).queues, warning)
    finally:
        later.close()
    assert q.load_config(queue.folder).source == 'default'                  # no database: the default, still loud
    path.unlink()
    path.mkdir()                                                             # a file that can't be read
    with q.transaction(queue.con):
        unreadable = q.load_config(queue.folder, queue.con)
    assert unreadable.source == 'last good' and unreadable.ignored.startswith("it can't be read: Is a directory")
    path.rmdir()
    with q.transaction(queue.con):
        absent = q.load_config(queue.folder, queue.con)                      # no file: the default, quietly
    assert (absent.source, absent.queues, absent.ignored, absent.warning()) == ('default', q.DEFAULT_QUEUES, None,
                                                                                 None)
    path.write_text('- name: regular\n', encoding='utf-8')
    with q.transaction(queue.con):
        broken = q.load_config(queue.folder, queue.con)                      # the default was the last in force
    assert broken.source == 'default' and broken.queues == q.DEFAULT_QUEUES
    assert broken.warning().endswith('): the default stays in force')


def test_after_waits_for_its_jobs_then_takes_its_turn_counting_its_wait_from_their_end(queue):
    """``run --after`` (Dec 18): a job waits in line, taking no place, while a job it names runs or waits, and says
    so; once they have all ended, however they ended, it is ready from the end of the last (``ready_ts``, the later
    of that and its join) and takes its turn.  ``--after-ok``: one that did not complete ends it ``skipped`` (its own
    turn says so); one that completed lets it run."""
    queue.set_load(3.0)
    first = queue.insert(status='running', place='regular-1', estimate=3600, kind='train', admitted_ts=NOW - 100)
    pipe = queue.insert(status='queued', estimate=60, queued_ts=NOW - 1000, after=json.dumps([first]))
    other = queue.insert(status='queued', estimate=3600, queued_ts=NOW)
    held = queue.turn(pipe, NOW)
    assert held.place is None and held.hold == f'after #{first}'
    assert held.waits == f'waits for #{first} (running) to end (--after)'
    assert ids(q.line(q.read_jobs(queue.con), q.JOBS_LANE, NOW)) == [other, pipe]   # the ready jobs first
    assert queue.turn(other, NOW).place == 'regular-2'
    q.update(queue.con, other, status='running', place='regular-2', admitted_ts=NOW)
    q.update(queue.con, first, status='failed', exit_code=1, finished_ts=NOW + 10)
    ready = queue.turn(pipe, NOW + 20)
    assert ready.place == 'express-1'
    q.update(queue.con, pipe, status='running', place='express-1', admitted_ts=NOW + 20)
    assert q.read_jobs(queue.con, 'id = ?', (pipe,))[0]['ready_ts'] == NOW + 10      # however it ended
    assert q.score(q.read_jobs(queue.con, 'id = ?', (pipe,))[0], NOW + 20) == 60 - 0.5 * 10
    strict = queue.insert(status='queued', estimate=60, after=json.dumps([first, other]), after_ok=1)
    assert queue.turn(strict, NOW + 30).hold == f'after #{other}'
    q.update(queue.con, other, status='completed', exit_code=0, finished_ts=NOW + 40)
    skipped = queue.turn(strict, NOW + 50)
    assert skipped.place is None and skipped.skip == (f'not run: #{first} failed (exit 1), and --after-ok asks each '
                                                      f'to complete')
    fine = queue.insert(status='queued', estimate=60, queued_ts=NOW + 60, after=json.dumps([other]), after_ok=1)
    assert queue.turn(fine, NOW + 61).place == 'regular-1'                # express: one start a minute
    assert q.read_jobs(queue.con, 'id = ?', (fine,))[0]['ready_ts'] == NOW + 60        # its join, the later


def test_the_busy_queues_start_one_job_a_minute_and_a_held_tools_job_starts_after_its_patience(queue):
    """Dec 18 (the design review: one reading of 34 would start a suite, a build and a read together): after a start
    in a queue the busy load holds, no other job but a training starts in one for a minute; under the line a build
    then starts.  Above it a tools job waits for the load, and starts once it has waited ``TOOLS_PATIENCE``."""
    queue.set_load(20.0)
    queue.insert(status='running', place='tools-1', lane=q.TOOLS_LANE, kind='build', admitted_ts=NOW)
    build = queue.insert(status='queued', lane=q.TOOLS_LANE, kind='build', queued_ts=NOW)
    short = queue.insert(status='queued', estimate=60, queued_ts=NOW)
    held = queue.turn(build, NOW + 30)
    assert held.place is None and held.hold == 'load'
    assert 'tools is closed: one start a minute while the load average sees the last: it started 30 seconds ago' in (
        held.waits)
    assert queue.turn(short, NOW + 30).place == 'regular-1'          # regular holds no load line: it starts
    assert queue.turn(build, NOW + 60).place == 'tools-2'
    q.update(queue.con, build, status='running', place='tools-2', admitted_ts=NOW + 60)
    queue.set_load(52.0)
    q.update(queue.con, 1, status='completed', finished_ts=NOW + 61)
    os.close(queue.fds.pop(1))
    late = queue.insert(status='queued', lane=q.TOOLS_LANE, kind=q.SUITE_KIND, queued_ts=NOW + 200)
    assert queue.turn(late, NOW + 300).place is None                 # load 52 above 45
    assert queue.turn(late, NOW + 200 + q.TOOLS_PATIENCE).place == 'tools-1'


def test_job_queues_shows_each_queue_open_or_closed_with_what_runs_and_waits_and_init_writes_the_default_once(
        queue, monkeypatch, capsys):
    """``triforce job queues``: where the queues come from, the load reading, each queue with what it runs, open or
    closed (why; closed but to trainings), its places taken, what runs in it and waits for it; the machine's rules
    by their keys with the trainings and suites running; each line in the order it starts, with what each job waits
    for.  ``--init`` writes the default file, never over one.  ``triforce job list`` begins with the queues, and a
    waiting job's state line ends with what holds it."""
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(queue.folder))
    queue.set_load(22.4)
    now = time.time()
    for place in ('spare-1', 'regular-1'):
        queue.insert(status='running', place=place, estimate=3600, queued_ts=now - 90, admitted_ts=now - 600,
                     name='a-b-c', kind='train')
    waiting = queue.insert(status='queued', estimate=3600, queued_ts=now - 30, name='w-x-y', kind='chain')
    third = queue.insert(status='queued', estimate=3600, queued_ts=now - 20, name='t-r-n', kind='train')
    after = queue.insert(status='queued', estimate=60, queued_ts=now - 10, name='a-f-t', kind='chain',
                         after=json.dumps([third]))
    assert job.main(['queues']) == 0
    shown = capsys.readouterr().out
    assert shown.splitlines()[0] == (f"queues: the default (there is no {q.config_path(queue.folder)}; "
                                     f"`triforce job queues --init` writes it)")
    assert ('  spare    1 place, any job; a training at any load, another job only while the load average is at or '
            'under 15: CLOSED but to trainings: load 22.4 above 15, 1 of 1 running') in shown
    assert '  regular  2 places, any job at any load: open, 1 of 2 running' in shown
    assert ('the machine (the entry without a name: - max-trainings: 2 / busy-load: 45 / max-suites: 1): '
            'max-trainings 2; busy-load 45: above it only trainings start in express, spare, tools, and under it one '
            'job a minute; max-suites 1') in shown
    assert '  trainings: 2 of at most 2 running (#1 a-b-c (train), #2 a-b-c (train))' in shown
    assert f'waiting for it: #{third}, #{waiting}' in shown
    assert f'      waits for a training slot (2 of 2 trainings running: #1, #2)' in shown
    assert f'      waits for #{third} (queued) to end (--after)' in shown
    assert job.main(['queues', '--init']) == 0
    assert q.config_path(queue.folder).read_text(encoding='utf-8') == q.DEFAULT_TEXT
    capsys.readouterr()
    assert job.main(['queues', '--init']) == 2 and 'is there already' in capsys.readouterr().err
    assert job.main(['list']) == 0
    listing = capsys.readouterr().out
    assert listing.splitlines()[0] == ('queues: express 0/1 · regular 1/2 · spare 1/1 closed but to trainings: load '
                                       '22.4 above 15 · tools 0/2 · trainings 2/2 · full suites 0/1')
    assert 'waits for a training slot (2 of 2 trainings running: #1, #2)' in listing
    assert re.search(r'queued ~1h00m waited \d+s  waits: training slot', listing), listing     # no place in line
    assert re.search(r'queued #1 ~1h00m waited \d+s\n', listing) and f'waits: after #{third}' in listing, listing


def test_turn_counts_only_live_jobs_and_a_held_place_lock(tmp_path):
    con = q.connect(tmp_path)
    fds = []
    try:
        def insert(**fields) -> int:
            cursor = con.execute(f"INSERT INTO jobs ({', '.join(fields)}) VALUES ({', '.join('?' * len(fields))})",
                                 tuple(fields.values()))
            fds.append(q.take_lock(q.lock_path(tmp_path, f'job-{cursor.lastrowid}')))
            return cursor.lastrowid
        insert(status='running', lane=q.JOBS_LANE, place='regular-1', estimate=3600, queued_ts=NOW)
        mine = insert(status='queued', lane=q.JOBS_LANE, estimate=3600, queued_ts=NOW)
        with q.transaction(con):
            assert q.turn(con, tmp_path, mine, NOW).place == 'regular-2'
        held = q.take_lock(q.lock_path(tmp_path, 'regular-2'))        # work of a dead wrapper still holds it
        with q.transaction(con):
            current = q.turn(con, tmp_path, mine, NOW)
        assert current.place is None and len(current.running) == 1
        os.close(held)
        os.close(fds[0])                                              # the running job's wrapper dies
        with q.transaction(con):
            assert q.turn(con, tmp_path, mine, NOW).place == 'regular-1'
        assert q.read_jobs(con, 'id = 1')[0]['status'] == 'dead'
    finally:
        for fd in fds[1:]:
            os.close(fd)
        con.close()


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
                  branch='r40-fresh', command=['triforce', 'train'],
                  progress={'steps': {'done': 250_000, 'total': 1_000_000, 'unit': 'steps', 'rate': 500.0}})
    lines = q.describe(running, NOW)
    assert lines[0] == 'Agent: Fresh40   Task: Retraining   Sub-task: d3'
    assert lines[1] == 'Train d3 on the new reward.'
    assert lines[2] == 'RUNNING regular 10m of ~40m'
    assert lines[3] == '[#####---------------] 250000/1e+06 steps  500 steps/s  ~25m left'
    counter = {**running, 'progress': {'runs': {'done': 12, 'total': None, 'unit': 'runs', 'rate': 0.5}}}
    assert q.describe(counter, NOW)[3] == '12 runs  0.5 runs/s  10m of ~40m'
    silent = {**running, 'progress': None}
    assert q.describe(silent, NOW)[3] == 'no progress data  10m of ~40m'
    queued = row(8, estimate=300, queued=NOW - 120, agent='A', task='T', subtask='S')
    assert q.tags(queued, NOW, place=2) == 'queued #2 express ~5m waited 2m'
    build = row(9, status='running', lane=q.TOOLS_LANE, place='tools-1', admitted_ts=NOW - 30,
                steps=[{'name': 'build', 'status': 'completed'}, {'name': 'test python', 'status': 'running'}])
    assert q.tags(build, NOW) == 'RUNNING tools 30s  step 2/2: test python'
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
                    ['env', 'CARGO_BUILD_JOBS=8', 'cargo'], ['TRIFORCE_NICE=0', 'python'], []):
        with pytest.raises(job.JobError):
            job.check_command(refused)


def test_a_command_that_names_a_trainings_entry_point_is_a_training():
    """Dec 18: a script around a training is a training (a third one in spare was problem 2); ``job.trains`` reads
    the command, ``--training`` declares the rest."""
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
    """A training run inside a job (not detached) would wait for a training slot its own job may hold, and a job
    ``--after`` the job it runs in, itself or through the ``--after`` of the jobs it names (the code review, Dec 18:
    #10 runs ``--after 11`` and #11 waits for #10), would wait for its own end: both refused before they join
    (exit 2)."""
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(tmp_path))
    con = q.connect(tmp_path)
    con.execute("INSERT INTO jobs (id, status) VALUES (41, 'running')")
    con.execute("INSERT INTO jobs (id, status, after) VALUES (42, 'queued', '[41]')")
    con.execute("INSERT INTO jobs (id, status, after) VALUES (43, 'queued', '[42]')")
    con.execute("INSERT INTO jobs (id, status) VALUES (44, 'queued')")
    con.close()
    monkeypatch.setenv(jobs.JOB_ID_ENV, '41')
    head = ['run', '--agent', 'A', '--task', 'T', '--subtask', 's', '--desc', 'Nested.', '--timeout', '5m']
    assert job.main([*head, '--training', '--', 'true']) == 2
    assert 'a training inside job #41 would wait for a training slot its job may hold' in capsys.readouterr().err
    assert job.main([*head, '--', 'bash', '-c', 'python -m triforce.lab.train']) == 2       # named, not declared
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
        job_id = wrapper.join({'agent': 'A', 'task': 'T', 'subtask': 's', 'verb': 'run', 'lane': q.JOBS_LANE,
                               'nice': 15})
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
    assert json.loads(answer.read_text()) == {'kind': 'chain', 'work': {'chain_steps': 12}, 'name': 'c'}
    script = subprocess.run([sys.executable, '-c', "from triforce import jobs; jobs.require_job(); print('x')"],
                            capture_output=True, text=True, env=env, check=True, stdin=subprocess.DEVNULL)
    assert 'x' not in script.stdout and json.loads(answer.read_text())['kind'] == 'script'


def test_progress_and_the_plan_go_to_the_jobs_row(tmp_path, monkeypatch):
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(tmp_path))
    con = q.connect(tmp_path)
    try:
        job_id = con.execute("INSERT INTO jobs (status) VALUES ('running')").lastrowid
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
    fields = {'agent': 'A', 'task': 'T', 'subtask': 'v', 'description': 'd', 'verb': 'golden', 'lane': q.JOBS_LANE,
              'kind': 'golden', 'name': 'A-T-v', 'command': ['sleep'], 'nice': os.nice(0), 'estimate': 1.0}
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
    fields = {'agent': 'Fresh40', 'task': 'T', 'subtask': 's', 'verb': 'run', 'lane': q.JOBS_LANE,
              'checkout': '/w/triforce-r40-fresh', 'nice': 15}
    first = job.Wrapper(tmp_path)
    first.join(fields)
    first.finish('completed', 0)
    second = job.Wrapper(tmp_path)
    second.join({**fields, 'agent': 'r40-fresh'})
    second.finish('completed', 0)
    assert 'ran jobs as Fresh40 before' in capsys.readouterr().err
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, signal.SIG_DFL if signum != signal.SIGINT else signal.default_int_handler)


def test_setup_makes_the_worktree_its_links_venv_and_build_as_one_tools_entry(tmp_path, monkeypatch):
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
    assert seen['fields']['lane'] == q.TOOLS_LANE and seen['fields']['nice'] >= job.TOOL_NICE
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


def test_the_record_keeps_every_job_and_says_what_the_lanes_really_ran(tmp_path):
    """Every ended job's row stays (queued, started, ended, place, estimate, command); the metrics the owner checks
    from them: fast-lane jobs that ran long, regular-lane jobs that ran short, kinds of job that are always quick."""
    assert q.what(['.venv/bin/triforce', '--models-dir', 'm', 'eval-chain', '--runs', '5']) == 'triforce eval-chain'
    assert q.what(['/x/.venv/bin/python', 'scripts/full_runs.py', 'runs250', '--out', 'o']) == \
        'python scripts/full_runs.py runs250'
    assert q.what(['python', '-m', 'pytest', '-q', 'tests', ';', 'cargo', 'test', '--release']) == 'pytest ; cargo test'
    con = q.connect(tmp_path)
    jobs = [  # (place, estimate, express, queued, started, ended, command)
        ('express-1', 500.0, 0, 0, 10, 2010, ['triforce', 'eval-chain']),            # fast lane, ran 2000 s
        ('express-1', 3000.0, 1, 0, 5, 305, ['triforce', 'eval-chain']),             # asked --express, ran 300 s
        ('regular-1', 4000.0, 0, 0, 100, 400, ['triforce', 'train']),                # regular, ran 300 s
        ('regular-2', 4000.0, 0, 0, 100, 5000, ['triforce', 'train']),
        *[('tools-1', None, 0, 0, 1, 31, ['maturin', 'develop', '--release'])] * 3,  # always out within 2 minutes
        ('tools-1', None, 0, 0, 1, 500, ['cargo', 'test'])]
    for place, estimate, express, queued, started, ended, command in jobs:
        con.execute("INSERT INTO jobs (name, status, place, estimate, express, queued_ts, admitted_ts, finished_ts, "
                    "command) VALUES ('n', 'completed', ?, ?, ?, ?, ?, ?, ?)",
                    (place, estimate, express, NOW + queued, NOW + started, NOW + ended, json.dumps(command)))
    con.execute("INSERT INTO jobs (name, status, queued_ts) VALUES ('live', 'running', ?)", (NOW,))
    try:
        rows = q.past(con)
        assert len(rows) == 8 and rows[0]['waited'] == 10 and rows[0]['ran'] == 2000 and rows[0]['total'] == 2010
        metrics = q.lane_metrics(rows)
    finally:
        con.close()
    assert metrics['jobs'] == {'express': 2, 'regular': 2, 'tools': 4}
    assert [row['ran'] for row in metrics['express_long']] == [2000]
    assert [row['ran'] for row in metrics['regular_short']] == [300]
    assert metrics['always_quick'] == [{'what': 'maturin develop', 'jobs': 3, 'longest': 31, 'waited': 1}]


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

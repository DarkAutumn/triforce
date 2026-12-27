"""The run plan (``triforce.runplan``, ``triforce plan``; docs/run-plan.md §7): the template, the derived states and
marks, the graph's walks, every write's refusals and exit codes, the queue's linkage (a job's end checks its item
off, the owner's rule of Dec 8), the export, the schema guard.  Each test has its own ``$TRIFORCE_QUEUE_DIR`` (both
databases in ``tmp_path``); no native module, no GPU."""

import json
import os
import random
import re
import shlex
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

from triforce import jobqueue as q
from triforce import runplan as rp
from triforce import runplan_cli as cli

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
DEC9 = datetime(2026, 12, 9, 10, 0).timestamp()


@pytest.fixture
def state_dir(tmp_path, monkeypatch):
    folder = tmp_path / 'state'
    folder.mkdir()
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(folder))
    groups = tmp_path / 'groups.yaml'
    groups.write_text('route: d3first\nteachers:\n  ganon:\n    members: [ganon@d3first]\n'
                      '  walkers:\n    members: [gibdo@d3first]\n', encoding='utf-8')
    monkeypatch.setattr(cli, 'GROUPS_FILE', groups)
    monkeypatch.setattr(rp, 'BACKUP_DIR', tmp_path / 'backup')
    return folder


@pytest.fixture
def con(state_dir):
    connection = rp.connect()
    yield connection
    connection.close()


def new(con, version='2.0.4.0') -> int:
    return rp.new_plan(con, version, 'Lead', template='none')['plan']


def phase(con, plan, key, *gate, items=()):
    rp.add_phase(con, plan, key, 'Lead', key.title(), on_phases=gate, on_items=items, no_gate=not gate and not items)


def item(con, plan, phase_key, title, agent='Lead', **fields) -> int:
    return rp.add_item(con, plan, phase_key, title, agent, **fields)['item']


def at(con, number: int):
    """The next item gets id ``number``."""
    if con.execute("UPDATE sqlite_sequence SET seq = ? WHERE name = 'items'", (number - 1,)).rowcount == 0:
        con.execute("INSERT INTO sqlite_sequence (name, seq) VALUES ('items', ?)", (number - 1,))


def row(number, status='running', name=None, queued_ts=1000.0, **fields) -> dict:
    """A queue row as ``jobqueue.read_jobs`` gives it."""
    return {'id': number, 'name': name or f'A-t-{number}', 'queued_ts': queued_ts, 'status': status, 'agent': 'A',
            'priority': 2, 'admitted_ts': time.time() - 10 if status != 'queued' else None,
            'finished_ts': queued_ts + 100 if status in q.ENDED else None,
            'exit_code': 0 if status == 'completed' else (1 if status == 'failed' else None), 'progress': {},
            'estimate': 600.0, **fields}


def view(con, plan, rows=(), now=None):
    """``rows``: the queue's ({} by default: readable, no jobs; None: unreadable)."""
    return rp.derive(rp.load(con, plan), {} if rows == () else rows, now or time.time())


def events(con) -> int:
    return con.execute('SELECT count(*) FROM events').fetchone()[0]


def snapshot_tables(con) -> tuple:
    return tuple(tuple(map(tuple, con.execute(f'SELECT * FROM {table} ORDER BY rowid')))
                 for table in ('plans', 'phases', 'items', 'deps', 'gates', 'links', 'events'))


def run(capsys, *args) -> tuple:
    code = cli.main([str(arg) for arg in args])
    captured = capsys.readouterr()
    return code, captured.out + captured.err


class Queue:
    """Rows in the test's own ``queue.db``; a live job's lock is held (its wrapper is there)."""

    def __init__(self, folder: Path):
        self.folder, self.locks = folder, {}

    def add(self, **fields) -> int:
        now = time.time()
        status = fields.get('status', 'running')
        data = {'agent': 'Stage90', 'task': 'tracks', 'subtask': 's1', 'description': 'x', 'verb': 'run',
                'priority': 2, 'kind': 'round', 'command': ['python', 'x.py'], 'cwd': '/tmp', 'status': status,
                'place': 'regular-1' if status != 'queued' else None, 'queued_ts': now - 120,
                'admitted_ts': now - 60 if status != 'queued' else None, 'estimate': 600.0,
                **fields}
        data.setdefault('name', f"{data['agent']}-{data['task']}-{data['subtask']}")
        connection = q.connect(self.folder)
        try:
            number = connection.execute("INSERT INTO jobs (status, priority) VALUES ('queued', 2)").lastrowid
            q.update(connection, number, **data)
        finally:
            connection.close()
        if status in q.LIVE:
            self.locks[number] = q.take_lock(q.lock_path(self.folder, f'job-{number}'))
        return number

    def end(self, number, status='completed', exit_code=0):
        connection = q.connect(self.folder)
        try:
            q.update(connection, number, status=status, exit_code=exit_code, finished_ts=time.time())
        finally:
            connection.close()
        if number in self.locks:
            os.close(self.locks.pop(number))

    def close(self):
        for fd in self.locks.values():
            os.close(fd)


@pytest.fixture
def queue(state_dir):
    line = Queue(state_dir)
    yield line
    line.close()


# ------------------------------------------------------------------------------------------------ the template

def test_new_makes_the_templates_eleven_phases_gates_closing_items_and_a_teacher_and_read_per_group(state_dir, capsys):
    code, out = run(capsys, 'new', '2.0.4.0', '--agent', 'Lead')
    assert code == 0 and out.startswith('plan 2.0.4.0 made (11 phases,')
    con = rp.connect()
    state = rp.load(con, rp.plan_id(con))
    assert [p['key'] for p in state.phases] == ['decide', 'build', 'data', 'stage1', 'reads', 'stage2', 'review',
                                                  'ppo', 'pick', 'land', 'retro']
    keys = {i['key']: i for i in state.items.values()}
    assert {'teacher-ganon', 'teacher-walkers', 'read-ganon', 'read-walkers', 'exit-ganon', 'exit-walkers',
            'arms-entered'} <= set(keys)
    assert sorted(k for k, i in keys.items() if i['closing']) == ['merged', 'tag', 'teachers-team']
    stage1 = state.phase_key('stage1')['id']
    assert sorted(state.gates[stage1]) == sorted([('phase', state.phase_key('data')['id']),
                                                  ('item', keys['merged']['id'])])
    assert state.deps[keys['read-ganon']['id']] == [keys['teacher-ganon']['id']]
    assert state.deps[keys['exit-ganon']['id']] == [keys['read-ganon']['id']]
    assert keys['exit-ganon']['phase'] == keys['teachers-team']['phase'] == state.phase_key('reads')['id']
    assert keys['merged']['owner'] == 'Lead' and keys['arms-entered']['owner'] == 'Lead'
    assert not state.gates.get(state.phase_key('build')['id'])
    view_ = rp.derive(state, {}, time.time())
    assert view_.inconsistent is None
    assert view_.phase_state[state.phase_key('ppo')['id']] == 'waiting'
    code, out = run(capsys, 'new', '2.0.5.0', '--agent', 'Lead', '--template', 'none')
    assert code == 0 and '(0 phases, 0 items)' in out
    assert con.execute("SELECT value FROM meta WHERE key = 'writer'").fetchone()[0] == str(rp.code_root())
    con.close()


# ------------------------------------------------------------------------------------------------ derived states

def test_each_row_of_the_state_table(con):
    plan = new(con)
    phase(con, plan, 'a')
    first, second, held, doing, done_, cancelled, failing = (item(con, plan, 'a', name) for name in
                                                             'first second held doing done cancelled failing'.split())
    rp.depend(con, second, [first], 'Lead')
    rp.block(con, held, 'Lead', 'the owner')
    rows = {1: row(1), 2: row(2, 'failed')}
    rp.start(con, doing, 'Lead', job=1, jobs=rows)
    rp.done(con, done_, 'Lead', 'ok', unstarted=True)
    rp.cancel(con, cancelled, 'Lead', 'not needed')
    rp.start(con, failing, 'Lead', job=2, jobs={2: row(2, 'running')})
    shown = view(con, plan, rows)
    assert {iid: shown.item_state[iid] for iid in (first, second, held, doing, done_, cancelled, failing)} == {
        first: 'ready', second: 'planned', held: 'blocked', doing: 'in_progress', done_: 'done',
        cancelled: 'cancelled', failing: 'blocked'}
    assert shown.blocked_text(failing).startswith('job #2 failed, exit 1')
    assert shown.blocked_text(held) == 'the owner'


def test_a_job_that_completes_checks_its_item_off_and_a_manual_item_gets_results_in(con):
    plan = new(con)
    phase(con, plan, 'a')
    auto, manual, two = item(con, plan, 'a', 'auto'), item(con, plan, 'a', 'manual', manual=True), item(con, plan, 'a', 'two')
    live = {1: row(1), 2: row(2), 3: row(3), 4: row(4)}
    rp.start(con, auto, 'Lead', job=1, jobs=live)
    rp.start(con, manual, 'Lead', job=2, jobs=live)
    rp.start(con, two, 'Lead', job=3, jobs=live)
    rp.link(con, two, 'Lead', jobs=live, job=[4])
    ended = {1: row(1, 'completed'), 2: row(2, 'completed'), 3: row(3, 'completed'), 4: row(4)}
    shown = view(con, plan, ended)
    assert shown.item_state[auto] == 'done' and auto in shown.auto and shown.finished(('i', auto))
    assert shown.item_state[manual] == 'in_progress' and shown.results_in(manual)
    assert [m['mark'] for m in shown.marks[manual]] == ['results_in']
    assert shown.item_state[two] == 'in_progress'                  # one of its jobs still runs
    assert shown.item_state[auto] == 'done' and rp.load(con, plan).items[auto]['state'] == 'doing'
    result = rp.settle(con, 'Lead', ended)
    assert result['items'] == [auto]
    stored = rp.load(con, plan).items[auto]
    assert stored['state'] == 'done' and stored['done_note'] == 'job #1 completed'
    assert rp.events(con, plan)[-1]['detail']['auto'] is True
    assert rp.settle(con, 'Lead', ended)['items'] == []
    assert rp.settle(con, 'Lead', None)['items'] == []              # unreadable: nothing settled
    failed_then_relaunch = {**ended, 3: row(3, 'failed'), 4: row(4, 'completed')}
    assert view(con, plan, failed_then_relaunch).item_state[two] == 'blocked'
    rp.ack(con, two, 'Lead', 3, 'OOM; relaunched as #4', jobs=failed_then_relaunch)
    assert view(con, plan, failed_then_relaunch).item_state[two] == 'done'


def test_marks_out_of_order_rests_on_and_anyway_and_finished_is_recursive(con):
    plan = new(con)
    phase(con, plan, 'a')
    phase(con, plan, 'b', 'a')
    root = item(con, plan, 'a', 'root')
    middle = item(con, plan, 'a', 'middle', after=[root])
    top = item(con, plan, 'a', 'top', after=[middle])
    later = item(con, plan, 'b', 'later')
    for iid in (root, middle, top):
        rp.done(con, iid, 'Lead', 'ok', unstarted=True)
    shown = view(con, plan)
    assert shown.phase_state[rp.load(con, plan).phase_key('a')['id']] == 'done'
    assert shown.item_state[later] == 'ready'
    result = rp.reopen_item(con, root, 'Lead', 'redo')
    assert 'this un-finishes' in result['message'] and '#2 middle was done on the earlier result' in result['message']
    assert rp.events(con, plan)[-1]['detail']['unfinishes']
    shown = view(con, plan)
    state = rp.load(con, plan)
    assert [m['mark'] for m in shown.marks[middle]] == ['out_of_order'] and shown.marks[middle][0]['root'] == root
    assert [m['mark'] for m in shown.marks[top]] == ['rests_on'] and shown.marks[top][0]['root'] == root
    assert not shown.finished(('i', top)) and shown.item_state[later] == 'planned'
    rp.done(con, root, 'Lead', 'redone', unstarted=True)
    assert view(con, plan).item_state[later] == 'ready'
    # done over an unfinished prerequisite (--anyway) is not finished; the phase reads "done, rests on"
    rp.reopen_item(con, root, 'Lead', 'again')
    with pytest.raises(rp.PlanError, match='waits for'):
        rp.start(con, later, 'Lead')
    rp.start(con, later, 'Lead', anyway='the owner wants it now')
    shown = view(con, plan)
    assert {m['mark'] for m in shown.marks[later]} == {'out_of_order', 'anyway'}
    assert shown.phase_state[state.phase_key('b')['id']] == 'active'
    rp.done(con, later, 'Lead', 'ok', anyway='still')
    shown = view(con, plan)
    assert not shown.finished(('i', later)) and shown.phase_state[state.phase_key('b')['id']] == 'done_rests'
    assert shown.phase_state[state.phase_key('a')['id']] == 'open'


def test_phase_states_in_their_precedence(con):
    plan = new(con)
    for key in ('empty', 'dropped', 'done', 'active', 'open'):
        phase(con, plan, key)
    phase(con, plan, 'waiting', 'empty')
    phase(con, plan, 'rests', 'done')
    rp.cancel(con, item(con, plan, 'dropped', 'x'), 'Lead', 'no')
    first = item(con, plan, 'done', 'x')
    rp.done(con, first, 'Lead', 'ok', unstarted=True)
    rp.start(con, item(con, plan, 'active', 'x'), 'Lead')
    item(con, plan, 'open', 'x')
    item(con, plan, 'waiting', 'x')
    rp.done(con, item(con, plan, 'rests', 'x'), 'Lead', 'ok', unstarted=True)
    rp.reopen_item(con, first, 'Lead', 'redo')
    rp.done(con, first, 'Lead', 'ok', unstarted=True)
    shown = view(con, plan)
    state = rp.load(con, plan)
    assert {p['key']: shown.phase_state[p['id']] for p in state.phases} == {
        'empty': 'empty', 'dropped': 'dropped', 'done': 'done', 'active': 'active', 'open': 'open',
        'waiting': 'waiting', 'rests': 'done'}
    rp.reopen_item(con, first, 'Lead', 'again')
    rp.start(con, first, 'Lead')
    shown = view(con, plan)
    assert shown.phase_state[state.phase_key('rests')['id']] == 'done_rests'
    assert shown.phase_state[state.phase_key('done')['id']] == 'active'
    # an empty phase blocks what is gated on it, and is the head of its pole
    pole = shown.long_pole(phase='waiting')
    assert pole['head'] == {'phase': state.phase_key('empty')['id'], 'node': 'end'}
    assert pole['head_text'] == 'phase empty has no items yet'
    assert shown.blockers(phase='waiting')['frontier'] == [{'phase': state.phase_key('empty')['id'], 'node': 'end'}]


# ------------------------------------------------------------------------------------------------ closing items

def test_a_closing_item_waits_for_later_items_not_for_those_after_it_and_one_a_phase(con):
    plan = new(con)
    phase(con, plan, 'build')
    phase(con, plan, 'other')
    merged = item(con, plan, 'build', 'merged', closing=True)
    late = item(con, plan, 'build', 'late fix')
    after = item(con, plan, 'build', 'after the merge', after=[merged])
    graph = rp.Graph(rp.load(con, plan))
    assert ('i', late) in [node for node, why in graph.prereq[('i', merged)] if why == 'closing']
    assert ('i', after) not in [node for node, _ in graph.prereq[('i', merged)]]
    other = item(con, plan, 'other', 'other', closing=True)
    second = item(con, plan, 'build', 'second')
    with pytest.raises(rp.PlanError, match='closing item already'):
        rp.edit_item(con, second, 'Lead', closing=True)
    with pytest.raises(rp.PlanError, match='closing item already'):
        rp.move_item(con, other, 'Lead', 'build')
    with pytest.raises(rp.PlanError, match='two closing items'):
        rp.remove_phase(con, plan, 'other', 'Lead', 'merge', move_items_to='build')
    rp.edit_item(con, merged, 'Lead', closing=False)
    rp.cancel(con, other, 'Lead', 'no')
    rp.edit_item(con, second, 'Lead', closing=True)
    rp.move_item(con, other, 'Lead', 'build')
    with pytest.raises(rp.PlanError, match='another closing item'):
        rp.reopen_item(con, other, 'Lead', 'back')


def test_adding_into_a_phase_whose_closing_item_is_done_needs_after_or_anyway(con):
    plan = new(con)
    phase(con, plan, 'build')
    merged = item(con, plan, 'build', 'merged', closing=True)
    rp.done(con, merged, 'Lead', 'all in', unstarted=True)
    before = events(con)
    with pytest.raises(rp.PlanError, match='--after'):
        item(con, plan, 'build', 'late')
    assert events(con) == before
    late = item(con, plan, 'build', 'late', after=[merged])
    assert view(con, plan).finished(('i', merged))
    result = rp.add_item(con, plan, 'build', 'really late', 'Lead', anyway='a fix the merge needs')
    assert 'this un-finishes #1 merged' in result['message']
    shown = view(con, plan)
    assert not shown.finished(('i', merged)) and shown.marks[late] == []
    phase(con, plan, 'next', 'build')
    rp.cancel(con, result['item'], 'Lead', 'no')
    rp.done(con, late, 'Lead', 'ok', unstarted=True)
    with pytest.raises(rp.PlanError, match='done and other work waits for it'):
        item(con, plan, 'build', 'too late', after=[merged])


# ------------------------------------------------------------------------------------------------ cycles

def _refused_cycle(con, call, *parts):
    before = snapshot_tables(con)
    with pytest.raises(rp.PlanError) as error:
        call()
    assert str(error.value).startswith('refused: a cycle: '), error.value
    for part in parts:
        assert part in str(error.value)
    assert snapshot_tables(con) == before


def test_cycles_are_refused_with_the_cycle_printed_and_nothing_written(con):
    plan = new(con)
    phase(con, plan, 'data')
    phase(con, plan, 'stage1', 'data')
    phase(con, plan, 'ppo', 'stage1')
    tracks = item(con, plan, 'data', 'Tracks', key='tracks')
    teacher = item(con, plan, 'stage1', 'Teacher', key='teacher-ganon')
    _refused_cycle(con, lambda: rp.depend(con, tracks, [teacher], 'Lead'),
                   '#1 tracks → #2 teacher-ganon → phase stage1 starts → phase data finished → #1 tracks')
    a, b = item(con, plan, 'data', 'a'), item(con, plan, 'data', 'b', after=[3])
    _refused_cycle(con, lambda: rp.depend(con, a, [b], 'Lead'), '#3 a → #4 b → #3 a')
    rp.depend(con, teacher, [tracks], 'Lead')
    _refused_cycle(con, lambda: rp.move_item(con, tracks, 'Lead', 'ppo'), 'phase ppo starts')
    # through the closing edges: c1 waits a1 (closing), a1 waits c2, c2 would wait a2 (closing), a2 waits c1
    phase(con, plan, 'p1')
    phase(con, plan, 'p2')
    c1 = item(con, plan, 'p1', 'c1', closing=True)
    c2 = item(con, plan, 'p2', 'c2')
    item(con, plan, 'p1', 'a1', after=[c2])
    item(con, plan, 'p2', 'a2', after=[c1])
    _refused_cycle(con, lambda: rp.edit_item(con, c2, 'Lead', closing=True), '(closing: waits for its phase)')
    # through --replace-with
    x, y = item(con, plan, 'data', 'x'), item(con, plan, 'data', 'y')
    z = item(con, plan, 'data', 'z', after=[x])
    rp.depend(con, x, [y], 'Lead')
    _refused_cycle(con, lambda: rp.cancel(con, y, 'Lead', 'gone', replace_with=z), f'#{x} x')
    # through --regate: C waits B waits A; A's item waits C's item; removing B regates C on A
    phase(con, plan, 'ra')
    phase(con, plan, 'rb', 'ra')
    phase(con, plan, 'rc', 'rb')
    rc = item(con, plan, 'rc', 'rc item')
    item(con, plan, 'ra', 'ra item', after=[rc])
    _refused_cycle(con, lambda: rp.remove_phase(con, plan, 'rb', 'Lead', 'not needed', regate=True),
                   'phase rc starts → phase ra finished')


# ------------------------------------------------------------------------------------------------ the walks

def _blockers_plan(con):
    """§5's `blockers` example, its ids and all."""
    plan = new(con)
    phase(con, plan, 'build')
    phase(con, plan, 'data')
    at(con, 20)
    rp.done(con, item(con, plan, 'build', 'The integration branch cut'), 'Lead', 'cut', unstarted=True)
    merged = item(con, plan, 'build', 'Every change merged', owner='Lead', closing=True)
    at(con, 44)
    fixes = item(con, plan, 'build', "Ganon's fixes built", owner='GanonScout')
    rp.block(con, fixes, 'GanonScout', "the owner's ruling on the boomerang")
    con.execute('UPDATE items SET hold_ts = ? WHERE id = ?', (DEC9, fixes))
    at(con, 50)
    for index in range(7):
        rp.done(con, item(con, plan, 'data', f'data {index}'), 'Lead', 'ok', unstarted=True)
    phase(con, plan, 'stage1')
    item(con, plan, 'stage1', 'Teacher: ganon', owner='GanonScout', key='teacher-ganon')
    at(con, 61)
    tracks = item(con, plan, 'data', 'Tracks rebuilt and pinned', owner='Stage90')
    item(con, plan, 'data', 'Preflight card for stage 1', owner='Lead', after=[tracks])
    rp.gate_phase(con, plan, 'stage1', 'Lead', add_phases=['data'], add_items=[merged])
    rows = {5501: row(5501, name='Stage90-tracks-s1',
                      progress={'train': {'done': 62, 'total': 100, 'rate': 38 / 2400, 'unit': 'steps'}})}
    rp.start(con, tracks, 'Stage90', job=5501, jobs=rows)
    return plan, rows


def test_the_blockers_example_of_the_design(con):
    plan, rows = _blockers_plan(con)
    shown = view(con, plan, rows, now=time.time())
    found = shown.blockers(57)
    lines = cli.render_tree(shown, found['tree'], found['frontier'])
    # The design's last line says "needs the owner": the plan can't know who a hold waits on (deviation, noted).
    assert lines == [
        "#57 Teacher: ganon (stage1, GanonScout) is PLANNED: 4 items ahead of it",
        "  phase stage1 starts after phase data (2 of 9 items left) and #21 Every change merged",
        "    ▶ #61 Tracks rebuilt and pinned (Stage90) IN PROGRESS · job #5501 running 62% · ~40m left",
        "    ○ #62 Preflight card for stage 1 (Lead) planned · waits on #61",
        "    ○ #21 Every change merged (Lead) planned · waits on #44",
        "      ■ #44 Ganon's fixes built (GanonScout) BLOCKED: the owner's ruling on the boomerang (Dec 9)",
        "can be worked on now to unblock it: #61 (running), #44 (blocked: needs a person)"]
    assert found['left'] == 4


def test_the_path_example_of_the_design_with_ties_and_unknown_estimates(con):
    plan = new(con)
    phase(con, plan, 'stage1')
    phase(con, plan, 'reads')
    phase(con, plan, 'stage2', 'reads')
    phase(con, plan, 'review', 'stage2')
    phase(con, plan, 'ppo', 'review')
    at(con, 40)
    for index in range(13):
        rp.done(con, item(con, plan, 'stage1', f'Teacher {index}'), 'Lead', 'ok', unstarted=True)
    at(con, 57)
    teacher = item(con, plan, 'stage1', 'Teacher: ganon', owner='GanonScout')
    rows = {5530: row(5530, name='GanonScout-teacher-s1',
                      progress={'train': {'done': 41, 'total': 100, 'rate': 59 / 15000, 'unit': 'steps'}})}
    rp.start(con, teacher, 'GanonScout', job=5530, jobs=rows)
    at(con, 70)
    item(con, plan, 'reads', 'Read: ganon', estimate='1h', after=[57])
    item(con, plan, 'reads', 'Read: walkers', estimate='30m')
    at(con, 74)
    item(con, plan, 'reads', 'Store team gen4-teachers', closing=True)
    item(con, plan, 'reads', 'Team chains', estimate='2h', after=[74])
    at(con, 80)
    item(con, plan, 'stage2', 'Recording', estimate='2h')
    item(con, plan, 'stage2', 'Copy', estimate='1h', after=[80])
    at(con, 83)
    item(con, plan, 'stage2', 'Correction', estimate='3h', after=[81])
    at(con, 86)
    item(con, plan, 'review', 'Review package')
    item(con, plan, 'review', 'Owner watched', after=[86])
    item(con, plan, 'review', 'Arms decided', after=[87])
    shown = view(con, plan, rows)
    pole = shown.long_pole(phase='ppo')
    # The design's example says "(3 items without an estimate)" of a pole that shows four: #74, #86, #87, #88.
    assert cli.path_lines(shown, pole, 'phase ppo') == [
        "before phase ppo: 11 items left, at the earliest 13h10m (4 items without an estimate)",
        "the long pole: #57 Teacher: ganon ▶ 4h10m → #70 Read: ganon ○ 1h → #74 Store team gen4-teachers ○ → "
        "#75 Team chains ○ 2h",
        "  → #80 Recording ○ 2h → #81 Copy ○ 1h → #83 Correction ○ 3h → #86 Review package ○ → #87 Owner watched ○ "
        "→ #88 Arms decided ○",
        "the head: #57 Teacher: ganon (GanonScout), in progress, job #5530 41% · ~4h10m left",
        "the last leg: phase stage1, 13 of 14 done: #57 Teacher: ganon is the last"]
    # not the last leg while another of its phase is unfinished
    rp.reopen_item(con, 40, 'Lead', 'redo')
    pole = view(con, plan, rows).long_pole(phase='ppo')
    assert pole['last_leg']['text'] == 'not yet: 2 left in stage1'


def test_ties_go_to_more_unknown_estimates_then_more_items(con):
    plan = new(con)
    phase(con, plan, 'a')
    phase(con, plan, 'b', 'a')
    short = item(con, plan, 'a', 'one hour', estimate='1h')
    unknown = item(con, plan, 'a', 'no estimate')
    item(con, plan, 'a', 'one hour too', estimate='1h', after=[unknown])
    pole = view(con, plan).long_pole(phase='b')
    assert pole['refs'][0] == {'item': unknown} and pole['unknown'] == 1 and pole['seconds'] == 3600.0
    assert short not in [ref.get('item') for ref in pole['refs']]


def test_snapshot_is_json_safe_and_keyed(con):
    plan, rows = _blockers_plan(con)
    shown = view(con, plan, {**rows, 9: row(9, name='Foo-x-y')})
    snap = rp.snapshot(shown, rp.recent_events(con, plan))
    json.dumps(snap)
    assert snap['default_target'] == 'stage1'
    target = next(p for p in snap['phases'] if p['key'] == 'stage1')['target']
    assert target['head'] == {'item': 61} and target['last_leg']['text'] == 'not yet: 2 left in data'
    assert target['blockers']['ref'] == {'phase': 'stage1', 'node': 'start'}
    assert snap['now_strip'] == {'running': [61], 'ready': [], 'blocked': [44], 'results_in': []}
    assert [entry['job'] for entry in snap['unplanned']] == [9]
    item61 = next(i for i in snap['items'] if i['id'] == 61)
    assert item61['jobs'][0]['status'] == 'running' and item61['time_left_text'] == '~40m'
    assert {'manual', 'auto_done', 'blockers', 'events', 'waits_for', 'needed_by'} <= set(item61)
    document = rp.document(con, rp.load_shown(con), rows, time.time())
    assert document['error'] is None and len(document['plans']) == 1
    assert rp.error_document('no run plan yet', 1.0)['plans'] == []


def test_an_item_in_progress_looks_running_queued_or_jobless_by_its_current_jobs(con):
    """The owner, Dec 20: a different icon for "queued, waiting" than for running.  Running: a current job runs;
    queued: its live jobs all wait in the queue; no job: none is queued or running; the queue unreadable: ▶ as
    before."""
    plan = new(con)
    phase(con, plan, 'a')
    running, queued, both, by_hand, ready = (item(con, plan, 'a', title) for title in
                                             ('running', 'queued', 'both', 'by hand', 'ready'))
    rows = {101: row(101), 102: row(102, status='queued'), 103: row(103, status='queued'), 104: row(104)}
    rp.start(con, running, 'Lead', job=101, jobs=rows)
    rp.start(con, queued, 'Lead', job=102, jobs=rows)
    rp.start(con, both, 'Lead', job=103, jobs=rows)
    rp.link(con, both, 'Lead', jobs=rows, job=[104])
    rp.start(con, by_hand, 'Lead')
    shown = view(con, plan, rows)
    assert {iid: shown.item_state[iid] for iid in (running, queued, both, by_hand)} == dict.fromkeys(
        (running, queued, both, by_hand), 'in_progress')
    assert shown.item_look == {running: 'in_progress', queued: 'queued', both: 'in_progress', by_hand: 'no_job',
                               ready: 'ready'}
    assert shown.counts(shown.state.items)['in_progress'] == 4
    assert shown.look_counts(shown.state.items) == {'planned': 0, 'ready': 1, 'in_progress': 2, 'queued': 1,
                                                    'no_job': 1, 'blocked': 0, 'done': 0, 'cancelled': 0}
    snap = rp.snapshot(shown)
    assert {entry['id']: entry['look'] for entry in snap['items']} == shown.item_look
    assert snap['looks'] == snap['phases'][0]['looks'] == shown.look_counts(shown.state.items)
    assert snap['counts']['in_progress'] == 4
    assert snap['now_strip']['running'] == [running, both, by_hand, queued]     # running first, queued last
    # the queued job starts: the item runs
    rows[102] = row(102)
    assert view(con, plan, rows).item_look[queued] == 'in_progress'
    # the queue can't be read: nothing derived from it, every item in progress keeps ▶
    unreadable = view(con, plan, None)
    assert {unreadable.item_look[iid] for iid in (running, queued, both, by_hand)} == {'in_progress'}
    # the CLI draws the same icons
    rows[102] = row(102, status='queued')
    shown = view(con, plan, rows)
    lines = cli.show_lines(shown, all_items=False)
    assert lines[0].endswith('items: 1 ready · 2 in progress · 1 queued · 1 no job running')
    assert '●1 ▶2 ◷1 ▷1' in lines[1]
    now = lines[lines.index('NOW') + 1:]
    groups = {name: [line for line in now[now.index(f'  {name}:') + 1:] if line.startswith('    ')][:2]
              for name in ('running', 'in progress, no job running', 'queued')}
    assert [line.split()[:2] for line in groups['running']] == [['▶', f'#{running}'], ['▶', f'#{both}']]
    assert groups['in progress, no job running'][0].split()[:2] == ['▷', f'#{by_hand}']
    assert groups['queued'][0].split()[:2] == ['◷', f'#{queued}'] and 'job #102 queued' in groups['queued'][0]
    assert cli._frontier_word(shown, {'item': queued}) == f"#{queued} (queued)"
    assert cli._frontier_word(shown, {'item': running}) == f"#{running} (running)"
    assert cli._frontier_word(shown, {'item': by_hand}) == f"#{by_hand} (in progress)"


def test_ready_iff_no_blockers_and_the_frontier_is_inside_the_blockers_over_random_operations(con):
    rng = random.Random(4)
    plan = new(con)
    for key, gate in (('p0', ()), ('p1', ('p0',)), ('p2', ()), ('p3', ('p1', 'p2'))):
        phase(con, plan, key, *gate)
    ids = []
    for _ in range(160):
        choice = rng.random()
        try:
            if choice < 0.3 or len(ids) < 4:
                after = rng.sample(ids, min(len(ids), rng.randint(0, 2)))
                ids.append(item(con, plan, f'p{rng.randint(0, 3)}', 'x', after=after, anyway='random'))
            elif choice < 0.5:
                rp.depend(con, rng.choice(ids), [rng.choice(ids)], 'Lead')
            elif choice < 0.65:
                rp.done(con, rng.choice(ids), 'Lead', 'ok', unstarted=True, anyway='random')
            elif choice < 0.75:
                rp.start(con, rng.choice(ids), 'Lead', anyway='random')
            elif choice < 0.82:
                rp.block(con, rng.choice(ids), 'Lead', 'wait')
            elif choice < 0.9:
                rp.reopen_item(con, rng.choice(ids), 'Lead', 'again')
            else:
                rp.cancel(con, rng.choice(ids), 'Lead', 'no', release=True)
        except rp.PlanError:
            pass
        shown = view(con, plan)
        assert shown.inconsistent is None
        for iid, stored in shown.state.items.items():
            if stored['state'] == 'cancelled':
                continue
            found = shown.blockers(iid)
            tree_items = set()
            stack = [found['tree']]
            while stack:
                node = stack.pop()
                if 'item' in node['ref'] and node['ref']['item'] != iid:
                    tree_items.add(node['ref']['item'])
                stack.extend(node['children'])
            if stored['state'] == 'todo' and not stored['hold']:
                assert (shown.item_state[iid] == 'ready') == (not found['tree']['children'])
            for ref in found['frontier']:
                if 'item' in ref:
                    assert ref['item'] in tree_items
                    assert shown.item_state[ref['item']] in ('ready', 'in_progress', 'blocked')
                else:
                    assert not shown.state.phase_items(ref['phase'])


# ------------------------------------------------------------------------------------------------ phases, cancel

def test_phase_removal(con):
    plan = new(con)
    phase(con, plan, 'a')
    phase(con, plan, 'b', 'a')
    phase(con, plan, 'c', 'b')
    moved = item(con, plan, 'b', 'unfinished work')
    with pytest.raises(rp.PlanError, match='--move-items-to'):
        rp.remove_phase(con, plan, 'b', 'Lead', 'merge')
    with pytest.raises(rp.PlanError, match='--regate'):
        rp.remove_phase(con, plan, 'b', 'Lead', 'merge', move_items_to='a')
    result = rp.remove_phase(con, plan, 'b', 'Lead', 'merge', move_items_to='a', regate=True)
    assert 'phase c now waits for: phase a, #1 unfinished work' in result['message']
    shown = view(con, plan)
    state = rp.load(con, plan)
    c = state.phase_key('c')['id']
    assert ('item', moved) in state.gates[c] and not shown.finished(('s', c))
    assert [p['key'] for p in state.phases] == ['a', 'c'] and [p['position'] for p in state.phases] == [1, 2]
    phase(con, plan, 'b', 'a')                      # the removed phase's key is free again
    with pytest.raises(rp.PlanError, match='no phase zz'):
        rp.remove_phase(con, plan, 'zz', 'Lead', 'x')


def test_cancel_with_dependents_release_and_replace(con):
    plan = new(con)
    phase(con, plan, 'a')
    old = item(con, plan, 'a', 'old')
    needs = item(con, plan, 'a', 'needs it', after=[old])
    phase(con, plan, 'b', items=[old])
    with pytest.raises(rp.PlanError, match='--release'):
        rp.cancel(con, old, 'Lead', 'gone')
    new_one = item(con, plan, 'a', 'new')
    rp.cancel(con, old, 'Lead', 'gone', replace_with=new_one)
    state = rp.load(con, plan)
    assert state.deps[needs] == [new_one] and ('item', new_one) in state.gates[state.phase_key('b')['id']]
    with pytest.raises(rp.PlanError, match='cancelled'):
        rp.depend(con, needs, [old], 'Lead')
    rp.cancel(con, new_one, 'Lead', 'gone too', release=True)
    state = rp.load(con, plan)
    assert needs not in state.deps and not state.gates.get(state.phase_key('b')['id'])
    assert [e['action'] for e in rp.events(con, plan)].count('release') == 2


# ------------------------------------------------------------------------------------------------ the transitions

def test_the_transition_table_with_exit_codes(state_dir, capsys, queue):
    assert run(capsys, 'new', '2.0.4.0', '--agent', 'Lead', '--template', 'none')[0] == 0
    run(capsys, 'phase', 'add', 'a', '--title', 'A', '--no-gate', '--agent', 'Lead')
    for title in ('one', 'two', 'three'):
        run(capsys, 'add', 'a', title, '--agent', 'Lead')
    code, out = run(capsys, 'done', '1', '--note', 'x', '--agent', 'Ann')
    assert code == 2 and 'not started' in out and '--unstarted' in out
    assert run(capsys, 'start', '1', '--agent', 'Ann') == (0, '#1 started by Ann; owner Ann\n')
    code, out = run(capsys, 'start', '1', '--agent', 'Ann')
    assert code == 3 and 'started by you' in out
    code, out = run(capsys, 'start', '1', '--agent', 'Bob')
    assert code == 2 and 'started by Ann' in out
    job = queue.add()
    code, out = run(capsys, 'start', '1', '--agent', 'Ann', '--job', job)
    assert code == 3 and f'job #{job} was NOT linked' in out and f'triforce plan link 1 --job {job}' in out
    code, out = run(capsys, 'done', '1', '--note', 'x', '--agent', 'Bob')
    assert code == 2 and 'owned by Ann' in out and '--for Ann' in out
    assert run(capsys, 'link', '1', '--job', job, '--agent', 'Ann')[0] == 0
    code, out = run(capsys, 'done', '1', '--note', 'x', '--agent', 'Ann')
    assert code == 2 and 'stop it first' in out
    code, out = run(capsys, 'stop', '1', '--reason', 'aside', '--agent', 'Ann')
    assert code == 2 and '--anyway' in out
    queue.end(job, 'failed', 1)
    code, out = run(capsys, 'stop', '1', '--reason', 'aside', '--agent', 'Ann')
    assert code == 0 and f'job #{job} (failed) answered by this stop' in out
    assert run(capsys, 'stop', '1', '--reason', 'aside', '--agent', 'Ann')[0] == 3
    code, out = run(capsys, 'done', '2', '--unstarted', '--note', 'checked', '--agent', 'Ann')
    assert code == 0
    assert run(capsys, 'done', '2', '--unstarted', '--note', 'checked', '--agent', 'Ann')[0] == 3
    code, out = run(capsys, 'done', '2', '--note', 'other', '--agent', 'Ann')
    assert code == 2 and 'another note' in out
    assert run(capsys, 'start', '2', '--agent', 'Ann')[1].count('reopen-item') == 1
    assert run(capsys, 'reopen-item', '2', '--reason', 'redo', '--agent', 'Lead')[0] == 0
    assert run(capsys, 'reopen-item', '2', '--reason', 'redo', '--agent', 'Lead')[0] == 3
    assert run(capsys, 'block', '3', '--reason', 'owner', '--agent', 'Ann')[0] == 0
    assert run(capsys, 'block', '3', '--reason', 'owner', '--agent', 'Ann')[0] == 3
    code, out = run(capsys, 'block', '3', '--reason', 'other', '--agent', 'Bob')
    assert code == 2 and 'held already by Ann' in out
    code, out = run(capsys, 'start', '3', '--agent', 'Ann')
    assert code == 2 and 'unblock' in out
    assert run(capsys, 'unblock', '3', '--agent', 'Ann')[0] == 0
    assert run(capsys, 'unblock', '3', '--agent', 'Ann')[0] == 2
    assert run(capsys, 'depend', '3', '--on', '2', '--agent', 'Ann')[0] == 0
    assert run(capsys, 'depend', '3', '--on', '2', '--agent', 'Ann')[0] == 3
    assert run(capsys, 'depend', '3', '--on', '2', '--agent', 'Bob')[0] == 2
    assert run(capsys, 'start', '3', '--agent', 'Ann')[0] == 2
    code, out = run(capsys, 'start', '3', '--agent', 'Ann', '--anyway', 'urgent')
    assert code == 0
    code, out = run(capsys, 'cancel', '3', '--reason', 'no', '--agent', 'Bob', '--for', 'Ann')
    assert code == 0
    assert run(capsys, 'cancel', '3', '--reason', 'no', '--agent', 'Bob', '--for', 'Ann')[0] == 3
    assert run(capsys, 'cancel', '3', '--reason', 'other', '--agent', 'Bob')[0] == 2
    assert run(capsys, 'note', '3', 'a thought', '--agent', 'Ann')[0] == 0
    assert run(capsys, 'note', '3', 'a thought', '--agent', 'Ann')[0] == 3
    code, out = run(capsys, 'start', '1', '--agent', 'Bob', '--owner', 'Bob', '--for', 'Ann')
    assert code == 0 and 'owner Bob' in out
    code, out = run(capsys, 'add', 'a', 'x', '--agent', 'Ann', '--json')
    assert code == 0 and json.loads(out)['item'] == 4


def test_racing_starts_one_wins_the_other_is_refused_naming_it(state_dir, con):
    plan = new(con)
    phase(con, plan, 'a')
    item(con, plan, 'a', 'x')
    con.close()
    script = 'import sys; from triforce import runplan_cli as c; sys.exit(c.main(sys.argv[1:]))'
    procs = [subprocess.Popen([PYTHON, '-c', script, 'start', '1', '--agent', name], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) for name in ('Ann', 'Bob')]
    results = sorted((proc.wait(), proc.stdout.read()) for proc in procs)
    assert [code for code, _ in results] == [0, 2]
    winner = 'Ann' if 'Ann' in results[0][1] else 'Bob'
    assert f'started by {winner}' in results[1][1]


def test_concurrent_writers_leave_no_cycle_and_events_match_successes(state_dir, con):
    plan = new(con)
    phase(con, plan, 'a')
    for index in range(6):
        item(con, plan, 'a', f'seed {index}')
    con.close()
    writer = r'''
import json, random, sys
from triforce import runplan as rp
con = rp.connect(); rng = random.Random(int(sys.argv[1])); ok = 0; ids = list(range(1, 7))
for step in range(12):
    try:
        if rng.random() < 0.4:
            ids.append(rp.add_item(con, None, 'a', 'x', sys.argv[2])['item'])
        else:
            rp.depend(con, rng.randint(1, max(ids)), [rng.randint(1, max(ids))], sys.argv[2])
        ok += 1
    except rp.PlanError:
        pass
print(json.dumps(ok))
'''
    reader = r'''
import time, sys
from triforce import runplan as rp
con = rp.connect(); seen = 0; end = time.time() + float(sys.argv[1])
while time.time() < end:
    view = rp.derive(rp.load(con, 1), {}, time.time())
    assert view.inconsistent is None, view.inconsistent
    seen += 1
print(seen)
'''
    read = subprocess.Popen([PYTHON, '-c', reader, '6'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    procs = [subprocess.Popen([PYTHON, '-c', writer, str(seed), f'W{seed}'], stdout=subprocess.PIPE, text=True)
             for seed in range(8)]
    successes = {f'W{seed}': json.loads(proc.communicate()[0]) for seed, proc in enumerate(procs)}
    out, err = read.communicate()
    assert read.returncode == 0, err
    con = rp.connect()
    state = rp.load(con, plan)
    assert rp.Graph(state).problems == []
    for actor, count in successes.items():
        assert con.execute('SELECT count(*) FROM events WHERE actor = ?', (actor,)).fetchone()[0] == count
    con.close()


# ------------------------------------------------------------------------------------------------ the queue

def test_failures_are_answered_only_deliberately(con):
    plan = new(con)
    phase(con, plan, 'a')
    task = item(con, plan, 'a', 'two seeds')
    live = {1: row(1), 2: row(2), 3: row(3)}
    rp.start(con, task, 'Lead', job=1, jobs=live)
    failed = {**live, 1: row(1, 'failed')}
    result = rp.link(con, task, 'Lead', jobs=failed, job=[2])
    assert 'job #1 failed and is still unanswered' in result['message']
    assert view(con, plan, failed).item_state[task] == 'blocked'
    with pytest.raises(rp.PlanError, match='has not failed'):
        rp.link(con, task, 'Lead', jobs=failed, job=[3], answers=[2])
    rp.link(con, task, 'Lead', jobs=failed, job=[3], answers=[1])
    assert view(con, plan, failed).item_state[task] == 'in_progress'
    gone = {3: row(3)}                                              # #2 vanished
    assert view(con, plan, gone).blocked_text(task) == 'job #2 is not in the queue any more'
    reused = {2: row(2, name='Foo-bar-baz', queued_ts=5000.0), 3: row(3)}
    assert 'job #2 is another job now' in view(con, plan, reused).blocked_text(task)
    rp.unlink(con, task, 'Lead', 'was a mistake', job=[2], jobs=gone)
    assert view(con, plan, gone).item_state[task] == 'in_progress'
    assert view(con, plan, None).item_state[task] == 'in_progress'     # unreadable: not blocked
    with pytest.raises(rp.PlanError, match='answered already'):
        rp.ack(con, task, 'Lead', 1, 'again', jobs=failed)


def test_after_reopen_and_start_old_jobs_are_history_and_no_results_in_until_a_new_job_ends(con):
    plan = new(con)
    phase(con, plan, 'a')
    task = item(con, plan, 'a', 'manual', manual=True)
    rp.start(con, task, 'Lead', job=1, jobs={1: row(1)})
    rp.done(con, task, 'Lead', 'read it', jobs={1: row(1, 'completed')})
    rp.reopen_item(con, task, 'Lead', 'redo')
    rp.start(con, task, 'Lead')
    shown = view(con, plan, {1: row(1, 'completed')})
    assert not shown.results_in(task) and not shown.jobs[task][0]['current']
    time.sleep(0.01)
    rp.link(con, task, 'Lead', jobs={2: row(2)}, job=[2])
    assert view(con, plan, {1: row(1, 'completed'), 2: row(2, 'completed')}).results_in(task)


def test_a_locked_queue_reads_unreadable_within_the_patience(state_dir, con, monkeypatch):
    plan = new(con)
    qcon = q.connect(state_dir)
    qcon.execute('BEGIN IMMEDIATE')
    began = time.monotonic()
    try:
        rows = rp.read_linked_jobs(rp.load(con, plan), patience=0.5)
    finally:
        qcon.execute('ROLLBACK')
        qcon.close()
    assert rows is None and time.monotonic() - began < 5
    assert rp.derive(rp.load(con, plan), rows, time.time()).rows is None


def test_a_unit_is_resolved_once_and_refused_when_it_never_joins(state_dir, capsys, queue, monkeypatch):
    run(capsys, 'new', '2.0.4.0', '--agent', 'Lead', '--template', 'none')
    run(capsys, 'phase', 'add', 'a', '--title', 'A', '--no-gate', '--agent', 'Lead')
    run(capsys, 'add', 'a', 'x', '--agent', 'Lead')
    monkeypatch.setattr(cli, 'UNIT_WAIT_SECONDS', 0.2)
    code, out = run(capsys, 'start', '1', '--agent', 'Lead', '--unit', 'tfjob-x')
    assert code == 2 and 'unit tfjob-x has not joined the queue' in out
    job = queue.add()
    q.detached_dir().mkdir(exist_ok=True)
    (q.detached_dir() / 'tfjob-x.log').write_text(f'triforce job: #{job} a-b-c queued\n', encoding='utf-8')
    code, out = run(capsys, 'start', '1', '--agent', 'Lead', '--unit', 'tfjob-x')
    assert code == 0 and f'job #{job} linked' in out
    con = rp.connect()
    assert [tuple(link) for link in con.execute("SELECT kind, value FROM links")] == [('job', str(job))]
    con.close()


def test_a_write_settles_the_items_their_jobs_checked_off(state_dir, capsys, queue):
    run(capsys, 'new', '2.0.4.0', '--agent', 'Lead', '--template', 'none')
    run(capsys, 'phase', 'add', 'a', '--title', 'A', '--no-gate', '--agent', 'Lead')
    run(capsys, 'add', 'a', 'x', '--agent', 'Lead')
    run(capsys, 'add', 'a', 'y', '--agent', 'Lead')
    job = queue.add()
    assert run(capsys, 'start', '1', '--agent', 'Lead', '--job', job)[0] == 0
    queue.end(job)
    code, out = run(capsys, 'show')
    assert code == 0 and '1 done' in out.splitlines()[0]
    con = rp.connect()
    assert con.execute('SELECT state FROM items WHERE id = 1').fetchone()[0] == 'doing'     # a read writes nothing
    code, out = run(capsys, 'start', '2', '--agent', 'Lead')
    assert '#1 done: its jobs completed (settled)' in out
    assert con.execute('SELECT state FROM items WHERE id = 1').fetchone()[0] == 'done'
    con.close()


# ------------------------------------------------------------------------------------------------ names, writer

def test_names_unknown_item_phase_plan_renamed_and_agent_near_miss(con, capsys):
    plan = new(con)
    phase(con, plan, 'stage1')
    item(con, plan, 'stage1', 'Teacher: ganon', key='teacher-ganon', owner='Stage90')
    with pytest.raises(rp.PlanError, match='did you mean teacher-ganon'):
        rp.item_id(con, 'teacher-gannon')
    with pytest.raises(rp.PlanError, match='did you mean stage1'):
        rp.add_item(con, plan, 'stage-1', 'x', 'Lead')
    with pytest.raises(rp.PlanError, match='did you mean 2.0.4.0'):
        rp.plan_id(con, '2.0.4.1')
    rp.rename_plan(con, '2.0.4.0', '2.1.0.0', 'Lead')
    with pytest.raises(rp.PlanError, match='renamed 2.1.0.0'):
        rp.plan_id(con, '2.0.4.0')
    assert rp.item_id(con, '2.1.0.0:teacher-ganon') == rp.item_id(con, "'#1'".strip("'")) == 1
    code, out = run(capsys, 'mine', '--agent', 'stage90')
    assert code == 0 and 'no items for stage90; did you mean Stage90?' in out
    new(con, '2.0.5.0')
    with pytest.raises(rp.PlanError, match='2 active plans'):
        rp.item_id(con, 'teacher-ganon')


def test_rename_moves_the_doc_allows_a_former_name_and_refuses_another_plans(con):
    plan = new(con)
    result = rp.rename_plan(con, '2.0.4.0', '2.1.0.0', 'Lead')
    assert 'docs/retrospectives/2.1.0.md' in result['message']
    assert rp.load(con, plan).plan['doc'] == 'docs/retrospectives/2.1.0.md'
    new(con, '2.0.5.0')
    with pytest.raises(rp.PlanError, match='another plan'):
        rp.rename_plan(con, '2.0.5.0', '2.0.4.0', 'Lead')
    rp.rename_plan(con, '2.1.0.0', '2.0.4.0', 'Lead')
    assert rp.load(con, plan).plan['version'] == '2.0.4.0'


def test_one_code_writes(state_dir, capsys, tmp_path):
    run(capsys, 'new', '2.0.4.0', '--agent', 'Lead', '--template', 'none')
    con = rp.connect()
    con.execute("UPDATE meta SET value = ? WHERE key = 'writer'", (str(tmp_path / 'main'),))
    con.close()
    code, out = run(capsys, 'phase', 'add', 'a', '--title', 'A', '--no-gate', '--agent', 'Lead')
    assert code == 2 and f"only {tmp_path / 'main'}'s does" in out and '.venv/bin/triforce plan' in out
    assert run(capsys, 'show')[0] == 0                              # reads work from any checkout


# ------------------------------------------------------------------------------------------------ the export

def test_export_in_place_stable_renamed_two_plans_check_and_create(state_dir, capsys, tmp_path, queue):
    repo = tmp_path / 'repo'
    (repo / 'docs/retrospectives').mkdir(parents=True)
    doc = repo / 'docs/retrospectives/2.0.4.md'
    run(capsys, 'new', '2.0.4.0', '--agent', 'Lead', '--template', 'none')
    run(capsys, 'phase', 'add', 'a', '--title', 'A', '--no-gate', '--agent', 'Lead')
    run(capsys, 'add', 'a', 'x', '--agent', 'Lead')
    code, out = run(capsys, 'export', '--repo', repo)
    assert code == 2 and '--create' in out
    assert run(capsys, 'export', '--repo', repo, '--create')[0] == 0
    doc.write_text('# 2.0.4.0\n\nbefore\n\n' + doc.read_text().split('\n\n', 1)[1] + '\nafter\n')
    assert run(capsys, 'export', '--check', '--repo', repo)[0] == 0
    job = queue.add()
    run(capsys, 'start', '1', '--agent', 'Lead', '--job', job)
    assert run(capsys, 'export', '--check', '--repo', repo)[0] == 1
    run(capsys, 'export', '--repo', repo)
    text = doc.read_text()
    assert text.startswith('# 2.0.4.0\n\nbefore\n\n') and text.endswith('\nafter\n')
    con = rp.connect()
    first = rp.export_block(rp.load(con, 1), rp.events(con, 1))
    rp.note(con, 'Lead', 'a note', item=1)
    queue.end(job, 'failed', 1)
    time.sleep(0.01)
    assert rp.export_block(rp.load(con, 1), rp.events(con, 1)) == first      # a note, a job ending, the clock
    assert run(capsys, 'export', '--check', '--repo', repo)[0] == 0
    run(capsys, 'rename', '2.0.4.0', '2.0.4.1', '--agent', 'Lead')
    run(capsys, 'export', '--repo', repo)
    text = doc.read_text()
    assert text.count('<!-- run-plan ') == 2 and '<!-- run-plan 2.0.4.1: written by' in text
    run(capsys, 'new', '2.0.4.2', '--agent', 'Lead', '--template', 'none')
    run(capsys, 'export', '--repo', repo, '--plan', '2.0.4.2')
    text = doc.read_text()
    assert text.count('<!-- run-plan ') == 4 and text.endswith('<!-- run-plan 2.0.4.2 end -->\n')
    con.close()


# ------------------------------------------------------------------------------------------------ the database

def test_the_schema_guard_both_ways_migrate_triggers_and_backup(con, state_dir, monkeypatch, tmp_path):
    plan = new(con)
    with pytest.raises(sqlite3.IntegrityError, match='append-only'):
        con.execute('UPDATE events SET actor = ?', ('x',))
    with pytest.raises(sqlite3.IntegrityError, match='append-only'):
        con.execute('DELETE FROM events')
    with pytest.raises(rp.AlreadySo):
        rp.migrate(con, 'Lead')
    con.execute("UPDATE meta SET value = '2' WHERE key = 'schema'")
    with pytest.raises(rp.PlanError, match="schema 2; this code knows 1: run main's"):
        rp.connect()
    with pytest.raises(rp.Unavailable, match='restart the training GUI from main'):
        rp.open_readonly()
    con.execute("UPDATE meta SET value = '1' WHERE key = 'schema'")
    monkeypatch.setattr(rp, 'SCHEMA', 2)
    monkeypatch.setattr(rp, 'MIGRATIONS', {1: ['ALTER TABLE items ADD COLUMN extra TEXT']})
    with pytest.raises(rp.PlanError, match='triforce plan migrate'):
        rp.connect()
    assert con.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()[0] == '1'   # never migrated
    migrating = rp.connect(check=False)
    assert rp.migrate(migrating, 'Lead')['message'] == 'plan.db migrated from schema 1 to 2'
    rp.connect().close()
    monkeypatch.setattr(rp, 'SCHEMA', 1)
    con.execute("UPDATE meta SET value = '1' WHERE key = 'schema'")
    copy = rp.backup(con, tmp_path / 'backups')
    other = sqlite3.connect(copy)
    assert other.execute('SELECT version FROM plans').fetchall() == [('2.0.4.0',)]
    assert other.execute('SELECT count(*) FROM events').fetchone()[0] == events(con)
    other.close()


def test_open_readonly_without_a_database(state_dir):
    with pytest.raises(rp.Unavailable, match='no run plan yet'):
        rp.open_readonly()
    assert not rp.db_path().exists()


# ------------------------------------------------------------------------------------------------ the texts

def _doc_commands() -> list:
    text = (ROOT / 'docs/run-plan.md').read_text(encoding='utf-8')
    section = text[text.index('### The AGENTS.md section'):text.index('## 6. The GUI tab')]
    flat = re.sub(r'\n>\s*', ' ', section)
    return re.findall(r'`([^`]*triforce (?:plan|job) [^`]*)`', flat)


PLACEHOLDERS = {'ITEM': '57', 'ID': '5501', 'N': '5497', 'OTHER': '44', 'PHASE': 'stage1', 'NAME': 'Agent',
                'YOURNAME': 'Agent', 'VERSION': '2.0.4.0'}


def test_every_command_of_the_agents_text_and_the_brief_parses_in_bash(tmp_path):
    commands = _doc_commands()
    assert len(commands) >= 6
    for command in commands:
        if '...' in command:
            continue
        out = subprocess.run(['bash', '-c', f'printf "%s\\n" {command}'], capture_output=True, text=True,
                             check=True).stdout.splitlines()
        assert out == [os.path.expanduser(arg) for arg in shlex.split(command)], command
        assert not any(arg.startswith('#') for arg in out), command
        if out[1:2] == ['plan'] or out[0].endswith('triforce') and out[1] == 'plan':
            args = [PLACEHOLDERS.get(arg, arg) for arg in out[out.index('plan') + 1:]]
            if '--agent' not in args and args[0] in cli.WRITES:
                args += ['--agent', 'Agent']
            cli.build_parser().parse_args(args)

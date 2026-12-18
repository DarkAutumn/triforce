"""The training GUI (Qt offscreen): chart ranges, log folders, the Jobs list over the machine's job queue
(``triforce.jobqueue``: a queue of the test's own), the web view."""

import importlib.util
import os
from pathlib import Path

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('training_gui', ROOT / 'training-gui.py')
gui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gui)


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


class FakeQueue:
    """A job queue (``triforce.jobqueue``) holding the rows ``triforce job`` writes; a live job's lock is held (its
    wrapper is there) until ``gone``."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.locks = {}

    def add(self, **fields) -> int:
        """A job: ``fields`` over a running round's (a queued job has no place and no admission yet); its id."""
        import time
        now = time.time()
        status = fields.get('status', 'running')
        row = {'agent': 'r40', 'task': 'queue', 'subtask': 'gui', 'description': 'Checks the GUI lists the queue.',
               'verb': 'run', 'lane': 'jobs', 'kind': 'round', 'command': ['python', 'scripts/train_round.py'],
               'cwd': str(ROOT), 'checkout': str(ROOT), 'branch': 'r40-queue', 'status': status,
               'place': 'regular-1' if status != 'queued' else None, 'queued_ts': now - 120,
               'admitted_ts': now - 60 if status != 'queued' else None, **fields}
        row.setdefault('name', '-'.join(str(row[key]) for key in ('agent', 'task', 'subtask')))
        con = gui.jobqueue.connect(self.directory)
        try:
            job_id = con.execute("INSERT INTO jobs (status) VALUES ('queued')").lastrowid
            gui.jobqueue.update(con, job_id, **row)
        finally:
            con.close()
        if status in gui.jobqueue.LIVE:
            self.locks[job_id] = gui.jobqueue.take_lock(gui.jobqueue.lock_path(self.directory, f'job-{job_id}'))
        return job_id

    def update(self, job_id, **fields):
        con = gui.jobqueue.connect(self.directory)
        try:
            gui.jobqueue.update(con, job_id, **fields)
        finally:
            con.close()

    def gone(self, job_id):
        """The job's wrapper dies: its lock is free (the next read marks it dead)."""
        os.close(self.locks.pop(job_id))

    def close(self):
        for fd in self.locks.values():
            os.close(fd)
        self.locks.clear()


@pytest.fixture(autouse=True)
def queue(tmp_path_factory, monkeypatch):
    """Every test's own job queue (``$TRIFORCE_QUEUE_DIR``), empty until it adds jobs, and a made-up load average of
    3 (``$TRIFORCE_LOADAVG``): the GUI never reads the machine's queue nor its load."""
    fake = FakeQueue(tmp_path_factory.mktemp('queue'))
    monkeypatch.setenv(gui.jobqueue.QUEUE_DIR_ENV, str(fake.directory))
    (fake.directory / 'loadavg').write_text('3.00 1.00 1.00 2/900 4242\n', encoding='utf-8')
    monkeypatch.setenv(gui.jobqueue.LOADAVG_ENV, str(fake.directory / 'loadavg'))
    yield fake
    fake.close()


def texts(lines):
    """The texts of a widget's lines (``TextLines.lines``: (text, colour, font))."""
    return [line[0] for line in lines]


def card_lines(card):
    """A job card's lines as its widgets hold them: its head's (headline, description, state) and its foot's (a note,
    the command)."""
    return texts(card.head.lines) + texts(card.foot.lines)


def bars(card):
    """A job card's counters as its progress bars hold them: (label, done, total, unit, fraction)."""
    return [(bar.counter['label'], bar.counter['done'], bar.counter['total'], bar.counter['unit'],
             bar.counter['fraction']) for bar in card.bars]


def one_box(view):
    """A job with a plan is one box (the owner, Nov 23): its card hidden, the header drawing ``job_box``; the box."""
    assert view.job_card.isHidden() and not view.header.isHidden()
    view.header.refresh()
    return view.header.box


def pill_texts(box):
    return [text for text, _ in box['pills']]


def is_runs_rate(text):
    """A chain's speed as ``fmt_rate`` says it, runs a second or the time a run takes (never a number below one)."""
    return text.endswith((' runs/s', ' s/run', ' min/run', ' h/run'))


def fact_texts(box):
    return [text for text, _ in box['facts']]


def series(values, label='success'):
    return {'label': label, 'color': gui.C.ok, 'points': list(enumerate(values, 1))}


@pytest.mark.parametrize('values,stop,expected', [
    ([0.95, 1.0], 0.99, (0.90, 1.0)),
    ([0.26, 0.60], 0.65, (0.20, 0.70)),
    ([0.26, 0.60], 0.90, (0.20, 0.90)),
    ([0.249, 0.90], 0.65, (0.0, 1.0)),
    ([0.25, 0.50], None, (0.20, 0.50)),
    ([1.0], 1.0, (0.90, 1.0)),
    ([0.8], 0.8, (0.80, 0.90)),
])
def test_success_bands_include_data_and_criterion(qapp, values, stop, expected):
    chart = gui.LineChart('Success', gui.fmt_pct, scale='success')
    references = [] if stop is None else [(stop, gui.C.faint, 'early stop')]
    chart.set_data([series(values)], references)
    assert chart.y_bounds() == expected


def test_success_range_retains_other_series_and_eval(qapp):
    chart = gui.LineChart('Success', gui.fmt_pct, scale='success')
    chart.set_data([series([0.95, 0.99], 'balanced'), series([0.60, 0.70], 'raw')],
                   [(0.99, gui.C.faint, 'early stop'), (0.40, gui.C.eval, 'eval')])
    assert chart.y_bounds() == (0.40, 1.0)
    chart.set_data([series([0.95, 0.99], 'balanced'), series([0.20, 0.70], 'curriculum')])
    assert chart.y_bounds() == (0.0, 1.0)


@pytest.mark.parametrize('values,expected', [
    ([-0.1, 0.7], (-0.3, 0.9)),
    ([-0.9, -0.5], (-1.1, -0.3)),
    ([0.5, 0.7], (0.3, 0.9)),
    ([0.0], (-0.2, 0.2)),
])
def test_health_padding_does_not_expand_to_zero(qapp, values, expected):
    chart = gui.LineChart('Health change', fmt=gui.fmt_hearts_change, scale='health')
    chart.set_data([series(values)], [(0.0, gui.C.faint, 'no change')])
    assert chart.y_bounds() == pytest.approx(expected)


def test_health_range_covers_real_and_total(qapp):
    chart = gui.LineChart('Health change', scale='health')
    chart.set_data([series([-0.8, -0.6], 'real'), series([0.3, 0.4], 'total')],
                   [(0.0, gui.C.faint, 'no change')])
    assert chart.y_bounds() == pytest.approx((-1.0, 0.6))


def test_chart_range_updates_when_switching_runs(qapp):
    chart = gui.LineChart('Success', gui.fmt_pct, scale='success')
    chart.set_data([series([0.0, 0.5])])
    assert chart.y_bounds() == (0.0, 1.0)
    chart.set_data([series([0.96, 0.99])])
    assert chart.y_bounds() == (0.90, 1.0)


def health_run(tmp_path, pairs):
    """A training run whose iterations 1, 2, ... log these (real, total) hearts changes."""
    run = gui.Run(tmp_path, 0, {'specialist': 'ow-start'})
    for iteration, (real, total) in enumerate(pairs, 1):
        run.apply({'event': 'progress', 'iteration': iteration,
                   'metrics': {'health_change': real, 'health_change_total': total}})
    return run


def health_series(run, skip=0):
    series, _ = gui.run_chart_data(run, skip)['health']
    return {s['label']: s['points'] for s in series}


def test_hearts_chart_draws_total_only_from_where_it_first_differs_from_real(tmp_path):
    """The health chart's 'total (+wasted)' says something only where hearts were wasted: a run whose total equals
    its real change everywhere shows 'real' alone (no total series at all); one whose total first differs at
    iteration 3 has it from iteration 3 on, every later iteration kept even where the two agree again."""
    same = health_run(tmp_path, [(-0.5, -0.5), (0.0, 0.0), (0.25, 0.25)])
    assert health_series(same) == {'real': [(1, -0.5), (2, 0.0), (3, 0.25)]}
    assert [s['label'] for s in gui.run_chart_data(same, 0)['health'][0]] == ['real']
    differs = health_run(tmp_path, [(-0.5, -0.5), (0.0, 0.0), (0.25, 0.5), (0.25, 0.25), (0.5, 0.75)])
    shown = health_series(differs)
    assert list(shown) == ['total (+wasted)', 'real']            # total first, as before
    assert shown['total (+wasted)'] == [(3, 0.5), (4, 0.25), (5, 0.75)]
    assert shown['real'] == [(1, -0.5), (2, 0.0), (3, 0.25), (4, 0.25), (5, 0.5)]
    # skipping startup past the first difference keeps the rest of the total
    assert health_series(differs, skip=3)['total (+wasted)'] == [(4, 0.25), (5, 0.75)]


def test_steps_per_second_chart_draws_both_trainers_progress_events(tmp_path):
    """The Steps / second chart draws the progress event's own 'sps', which both trainers write: ``triforce train``
    also copies 'charts/SPS' into its metrics, a lab run (``triforce.lab.train``, a family a row) does not, and the
    chart said 'no data yet' for every lab run (the owner, Dec 7)."""
    def sps_points(metrics):
        run = gui.Run(tmp_path, 0, {'specialist': 'gibdo@d3first'})
        for iteration, sps in enumerate([491.4, 612.1, 1043.2], 1):
            run.apply({'event': 'progress', 'iteration': iteration, 'steps': iteration * 14742, 'sps': sps,
                       'metrics': metrics(sps)})
        series, _ = gui.run_chart_data(run, 0)['sps']
        return [s['points'] for s in series]

    expected = [[(1, 491.4), (2, 612.1), (3, 1043.2)]]
    assert sps_points(lambda sps: {'success_rate': 0.5, 'teacher_coeff': 0.0}) == expected       # lab
    assert sps_points(lambda sps: {'success_rate': 0.5, 'charts/SPS': sps}) == expected          # triforce train


def iso(ts):
    from datetime import datetime, timezone
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def running_plan(pid, created):
    import socket
    return {'status': 'running', 'host': socket.gethostname(), 'pid': pid, 'created': iso(created)}


def test_plan_alive_rejects_a_reused_pid():
    import subprocess
    import time
    child = subprocess.Popen(['sleep', '5'])
    try:
        assert gui.plan_alive(running_plan(child.pid, time.time() - 3600)) is False
    finally:
        child.kill()
        child.wait()
    assert gui.plan_alive(running_plan(os.getpid(), time.time())) is True
    assert gui.plan_alive(running_plan(child.pid, time.time())) is False      # reaped: no such process


def finished_plan_folder(tmp_path, plan_status, pid=None):
    import json
    import time
    plan = {**running_plan(pid or os.getpid(), time.time()), 'status': plan_status, 'name': 'r1',
            'runs': [{'index': 0, 'specialist': 'ow-start', 'status': 'evaluating'},
                     {'index': 1, 'specialist': 'ow-octorok', 'status': 'interrupted'}]}
    (tmp_path / gui.PLAN_FILE).write_text(json.dumps(plan))
    events = [{'event': 'start', 'target_steps': 100}, {'event': 'train_end'}, {'event': 'eval_start'}]
    (tmp_path / 'ow-start.jsonl').write_text(''.join(json.dumps(event) + '\n' for event in events))
    training = gui.Training(tmp_path)
    training.poll()
    return training


def test_a_finished_plan_has_no_active_run(tmp_path):
    training = finished_plan_folder(tmp_path, 'interrupted')
    assert not set(training.statuses()) & set(gui.ACTIVE)
    assert training.statuses() == ['interrupted', 'interrupted']
    assert training.active_index() is None


def test_a_running_plan_still_evaluates(tmp_path):
    training = finished_plan_folder(tmp_path, 'running')
    assert training.statuses() == ['evaluating', 'interrupted']
    assert training.active_index() == 0


def test_log_folders_sort_newest_first_by_day_then_number(tmp_path):
    names = ['261110_999_a', '261110_1000_b', '261109_1200_c', '261110_002_d', '261111_001_e']
    for name in names:
        (tmp_path / name).mkdir()
        (tmp_path / name / gui.PLAN_FILE).write_text('{}')
    (tmp_path / '261112_007_no-plan').mkdir()           # not a log folder: no plan file
    assert [p.name for p in gui.find_log_dirs(tmp_path)] == ['261111_001_e', '261110_1000_b', '261110_999_a',
                                                            '261110_002_d', '261109_1200_c']


def test_run_series_cache_follows_new_progress_and_clear(tmp_path):
    run = gui.Run(tmp_path, 0, {'specialist': 'ow-start'})
    for iteration in (1, 2, 3):
        run.apply({'event': 'progress', 'iteration': iteration, 'metrics': {'success_rate': iteration / 10}})
    first = run.series('success_rate')
    assert first == [(1, 0.1), (2, 0.2), (3, 0.3)]
    assert run.last('reward/total') is None
    assert run.series('success_rate') is first
    run.apply({'event': 'progress', 'iteration': 4, 'metrics': {'success_rate': 0.4}})
    assert run.series('success_rate') == [(1, 0.1), (2, 0.2), (3, 0.3), (4, 0.4)]
    assert first == [(1, 0.1), (2, 0.2), (3, 0.3)]          # a list handed out is never changed
    assert run.series('success_rate', skip=2) == [(3, 0.3), (4, 0.4)]
    run.apply({'event': 'start', 'start_iteration': 3})     # a resumed run: the cutoff moves
    assert run.series('success_rate') == [(4, 0.4)]
    run.clear()
    assert run.series('success_rate') == []


def test_jsonl_tail_reads_complete_lines_and_resets_on_truncation_or_replacement(tmp_path):
    import json
    path = tmp_path / 'a.jsonl'
    tail = gui.JsonlTail(path)

    def line(n):
        return json.dumps({'seq': n, 'event': 'progress'}) + '\n'

    def poll():
        reset, events = tail.poll()
        return reset, [event['seq'] for event in events]

    assert poll() == (False, [])                                # no file yet
    path.write_text(line(0) + line(1)[:10])
    assert poll() == (False, [0])                               # a partial line waits for its newline
    with open(path, 'a', encoding='utf-8') as file:
        file.write(line(1)[10:])
    assert poll() == (False, [1])
    assert poll() == (False, [])                                # nothing new
    with open(path, 'a', encoding='utf-8') as file:
        file.write('not json\n[1, 2]\n\n' + line(2))
    assert poll() == (False, [2])                               # garbage, a non-object and a blank line skipped
    with open(path, 'ab') as file:
        file.write(b'\xff\xfe{"seq": 9}\n' + line(3).encode())
    assert poll() == (False, [3])                               # a non-UTF-8 line skipped
    path.write_text(line(10))
    assert poll() == (True, [10])                               # truncated in place
    replacement = tmp_path / 'b.jsonl'
    replacement.write_text(line(20) + line(21))
    os.replace(replacement, path)
    assert poll() == (True, [20, 21])                           # replaced (new inode)


def test_jsonl_tail_shares_the_metric_keys_of_every_event(tmp_path):
    """A progress event's metrics repeat the same keys every iteration: the tail keeps one string a key, not one an
    event (a lab run's four families: 218 MB -> 55 MB)."""
    path = tmp_path / 'wallmaster@d3first.jsonl'
    write_events(path, [{'event': 'progress', 'iteration': i, 'metrics': {'room/7:0x0d/W/success_rate': 0.5}}
                        for i in (1, 2)])
    _, (first, second) = gui.JsonlTail(path).poll()
    assert next(iter(first['metrics'])) is next(iter(second['metrics']))


def room_progress(iteration, rooms):
    """A lab family's progress event as ``triforce.metrics`` writes it: ``rooms`` '7:0x0d/W' -> (episodes, success
    rate, hits an episode, {start: (episodes, success rate)}); the family's episodes and success over all of them."""
    metrics = {'linger/room/7:0x0d/episodes': 1.0}                   # not a room/... metric
    for room, (episodes, rate, hits, starts) in rooms.items():
        metrics.update({f'room/{room}/episodes': float(episodes), f'room/{room}/success_rate': rate,
                        f'room/{room}/hits': hits})
        for start, (count, start_rate) in starts.items():
            metrics.update({f'room/{room}/{start}_episodes': float(count),
                            f'room/{room}/{start}_success_rate': start_rate})
    episodes = sum(count for count, *_ in rooms.values())
    metrics['episodes'] = float(episodes)
    if episodes:
        metrics['success_rate'] = sum(count * rate for count, rate, *_ in rooms.values()) / episodes
    return {'event': 'progress', 'iteration': iteration, 'metrics': metrics}


def room_entry(iteration, episodes, successes, hits, **starts):
    """A ``Run.rooms`` entry: ``starts`` start -> (episodes, successes), in ``ROOM_STARTS``' order, none 0."""
    return (iteration, episodes, successes, hits,
            *[count for start, _ in gui.ROOM_STARTS for count in starts.get(start, (0, 0))])


def test_a_familys_rooms_are_read_once_and_follow_new_progress(tmp_path, monkeypatch):
    """``Run.rooms``: each room and door's iterations as counts (rates times episodes), read from the progress
    events once and extended with the new ones only; forgotten with the stream."""
    run = gui.Run(tmp_path, 0, {'specialist': 'wallmaster@d3first'})
    read = []
    room_counts = gui.room_counts
    monkeypatch.setattr(gui, 'room_counts', lambda metrics: read.append(metrics) or room_counts(metrics))
    run.apply(room_progress(1, {'7:0x0d/W': (2, 0.5, 6.5, {'seed': (2, 0.5), 'route': (1, 1.0), 'other': (1, 0.0)})}))
    run.apply(room_progress(2, {'1:0x45/W': (1, 1.0, 0.0, {'seed': (1, 1.0)}), '7:0x0d/W': (1, 0.0, 3.0, {})}))
    rooms = run.rooms()
    assert rooms == {'7:0x0d/W': [room_entry(1, 2, 1, 13, seed=(2, 1), route=(1, 1), other=(1, 0)),
                                  room_entry(2, 1, 0, 3)],
                     '1:0x45/W': [room_entry(2, 1, 1, 0, seed=(1, 1))]}
    assert run.rooms() is rooms and len(read) == 2
    run.apply(room_progress(3, {}))                                 # nothing finished: no room
    run.apply(room_progress(4, {'1:0x45/W': (3, 2 / 3, 1 / 3, {})}))
    assert run.rooms()['1:0x45/W'][-1] == room_entry(4, 3, 2, 1) and len(read) == 4  # only the new events read
    run.clear()
    assert run.rooms() == {}


def test_room_rows_weigh_every_episode_and_keep_a_room_without_episodes_in_the_window():
    """The Rooms table over the 50 iterations up to the last: successes over episodes (an iteration that finished 3
    counts 3 times one that finished 1), hits an episode, each start's split, each room's share; a room with nothing
    in the window keeps its row without a rate; a window with nothing in it at all, every row so."""
    rooms = {'7:0x0d/W': [room_entry(50, 5, 5, 0),                                 # just before the window
                          room_entry(55, 1, 1, 2, seed=(1, 1)), room_entry(60, 3, 0, 10, seed=(3, 0), route=(2, 0))],
             '1:0x45/W': [room_entry(70, 1, 1, 0, seed=(1, 1)), room_entry(100, 1, 1, 0, seed=(1, 1), other=(1, 1))],
             '9:0x55/E': [room_entry(10, 4, 4, 0)]}
    rows = {row['room']: row for row in gui.room_rows(rooms, 100)}
    assert list(rows) == ['1:0x45/W', '7:0x0d/W', '9:0x55/E']                     # by level, room, door
    assert rows['7:0x0d/W'] == {'room': '7:0x0d/W', 'episodes': 4, 'rate': 0.25, 'hits': 3.0, 'share': 4 / 6,
                                'starts': {'seed': (4, 0.25), 'route': (2, 0.0)}, 'last': 60}
    assert rows['1:0x45/W'] == {'room': '1:0x45/W', 'episodes': 2, 'rate': 1.0, 'hits': 0.0, 'share': 2 / 6,
                                'starts': {'seed': (2, 1.0), 'other': (1, 1.0)}, 'last': 100}
    assert rows['9:0x55/E'] == {'room': '9:0x55/E', 'episodes': 0, 'rate': None, 'hits': None, 'share': None,
                                'starts': {}, 'last': 10}
    empty = gui.room_rows(rooms, 500)
    assert [(row['episodes'], row['rate'], row['share'], row['last']) for row in empty] == [
        (0, None, None, 100), (0, None, None, 60), (0, None, None, 10)]
    assert gui.room_rows({}, 100) == []


def test_success_smooths_episode_weighted_over_its_window():
    """``rolling_rate``: at each iteration with episodes in its window, the window's successes over its episodes."""
    counts = [(1, 1, 1), (2, 3, 0), (5, 2, 2), (9, 0, 0)]
    assert gui.rolling_rate(counts, window=3) == [(1, 1.0), (2, 0.25), (5, 1.0)]       # 9: nothing in (6, 9]
    assert gui.rolling_rate(counts, window=10) == [(1, 1.0), (2, 0.25), (5, 0.5), (9, 0.5)]
    assert gui.rolling_rate([]) == []


def wallmaster_events(iterations=60):
    """Wallmaster's two rooms (the owner, Dec 7): 7x0d an episode every iteration, all failing with 6 hits; 1x45
    one every other iteration, all succeeding."""
    events = [{'event': 'start', 'ts': 1000.0, 'target_steps': 1000, 'target_iterations': 100, 'start_iteration': 0,
               'start_steps': 0, 'steps_per_update': 10}]
    for iteration in range(1, iterations + 1):
        rooms = {'7:0x0d/W': (1, 0.0, 6.0, {'seed': (1, 0.0), 'route': (1, 0.0)})}
        if iteration % 2 == 0:
            rooms['1:0x45/W'] = (1, 1.0, 0.0, {'seed': (1, 1.0), 'other': (1, 1.0)})
        events.append({**room_progress(iteration, rooms), 'ts': 1000.0 + iteration, 'steps': 10 * iteration,
                       'sps': 10.0})
    return events


def test_the_rooms_table_and_charts_split_a_familys_success(tmp_path, monkeypatch):
    """The family's success mixes its rooms; the Rooms table splits it over the last 50 iterations (episode-weighted,
    each start's split, hits an episode, the family's own row), each room's chart smooths it, and the Success chart
    has the family's smoothed beside the raw one."""
    monkeypatch.setattr(gui, '_ROOM_NAMES', {(7, 0x0d, False): 'Wallmaster Room'})
    run = gui.Run(tmp_path, 0, {'specialist': 'wallmaster@d3first'})
    for event in wallmaster_events():
        run.apply(event)
    (kind, title, table), (_, _, note) = gui.room_sections(run)
    assert kind == 'table' and title == 'Rooms · last 50 iterations (it 11–60) · episode-weighted'
    assert table[0] == ['room · door', 'success', 'episodes', 'seed', 'route layout', 'other layout', 'hits/ep']
    assert [[text for text, _ in row] for row in table[1:]] == [
        ['1x45 W', '100%', '25 · 33%', '100% · 25', '–', '100% · 25', '0.0'],
        ['7x0d W · Wallmaster Room', '0%', '50 · 67%', '0% · 50', '0% · 50', '–', '6.0'],
        ['family (every episode)', '33%', '75', '', '', '', '']]
    assert table[2][1][1] == gui.C.bad and table[1][1][1] == gui.C.ok                # red bad, blue good
    assert note == [(gui.ROOM_NOTE, gui.C.faint)]
    charts = gui.room_chart_data(run, 0)
    assert [title for title, _ in charts] == ['1x45 W', '7x0d W · Wallmaster Room']
    assert [series[0]['points'][-1] for _, series in charts] == [(60, 1.0), (60, 0.0)]
    assert [series[0]['color'] for _, series in charts] == [gui.C.ok, gui.C.bad]
    success = {s['label']: s['points'] for s in gui.run_chart_data(run, 0)['success'][0]}
    assert success['success'][-2:] == [(59, 0.0), (60, 0.5)]                        # raw: which rooms finished
    assert success['smoothed'][-1] == (60, 25 / 75) and success['smoothed'][0] == (1, 0.0)
    assert gui.room_sections(gui.Run(tmp_path, 1, {'specialist': 'zol'})) == []      # no room metrics


def test_rooms_are_named_in_the_owners_notation_with_game_yaml_names(tmp_path):
    """'7:0x0d/W' -> '7x0d W', 'ox1f' on the overworld, with game.yaml's name (its ``*`` left off) where it has one,
    read with the standard library: a room's own ``name``, not an exit's."""
    yaml = tmp_path / 'game.yaml'
    yaml.write_text("rooms:\n"
                    "- level: 0\n  location: '0x1f'\n  exits:\n    S:\n      level: 0\n      location: '0x2f'\n"
                    "      name: an exit's\n"
                    "- level: 3\n  location: '0x59'  # Manhandla's north\n"
                    "  name: Second Factor*  # the owner (Nov 28): five Red Darknuts\n"
                    "- level: 0\n  location: '0x0a'\n  in_cave: true\n  name: \"White Sword\"\n")
    names = gui.read_room_names(yaml)
    assert names == {(3, 0x59, False): 'Second Factor', (0, 0x0a, True): 'White Sword'}
    assert gui.room_label('3:0x59/E', names) == '3x59 E · Second Factor'
    assert gui.room_label('0:0x1f/S', names) == 'ox1f S'
    assert gui.room_label('0:0x0a:cave/S', names) == 'ox0a cave S · White Sword'
    assert gui.room_label('nonsense', names) == 'nonsense'
    assert gui.read_room_names(tmp_path / 'missing.yaml') == {}
    assert gui.read_room_names()[(3, 0x59, False)] == 'Second Factor'                # this checkout's


def test_charts_draw_at_most_four_points_a_pixel_column():
    """A 2,000-iteration success swinging 0 to 1 every iteration in a 100-pixel chart: each pixel column's first,
    lowest, highest and last point, in order, and its highest for the area; fewer points than pixels: all of them."""
    points = [(i, float(i % 2)) for i in range(1, 2001)]
    line, top = gui.decimate(points, 1, 1999, 100)
    assert len(top) == 101 and len(line) <= 4 * 101
    assert line[0] == points[0] and line[-1] == points[-1] and line == sorted(line)
    assert {y for _, y in line} == {0.0, 1.0} and {y for _, y in top[:-1]} == {1.0}
    assert top[-1] == points[-1]                                    # the last column has iteration 2000 alone
    few = [(1, 0.2), (2, 0.5), (3, 0.1)]
    assert gui.decimate(few, 1, 2, 300) == (few, few)


def test_the_rooms_and_events_tabs_fill_only_while_shown(qapp, tmp_path, monkeypatch):
    """The window redraws the selected family on every progress event of its plan: the Rooms and Events tabs are
    filled when shown, not before; the Success chart says what success is."""
    import time
    monkeypatch.setattr(gui, '_ROOM_NAMES', {})
    folder = web_plan(tmp_path, '261207_001_lab', created=time.time(), kind=gui.LAB_KIND,
                      runs=[({'specialist': 'wallmaster@d3first', 'status': 'running'}, wallmaster_events())])
    model = gui.Training(folder)
    model.poll()
    pane = gui.DetailPane()
    pane.resize(700, 900)
    pane.refresh(model, 0)
    assert pane.charts['success'].toolTip() == gui.SUCCESS_NOTE
    assert pane.rooms.sections == [] and pane.room_charts == [] and pane.events.toPlainText() == ''
    pane.tabs.setCurrentWidget(pane.rooms_tab)
    assert pane.rooms.sections[0][1].startswith('Rooms · last 50 iterations (it 11–60)')
    assert [chart.title for chart in pane.room_charts] == ['1x45 W', '7x0d W']
    pane.grab()
    write_events(folder / 'wallmaster@d3first.jsonl', wallmaster_events(61))
    model.poll()
    pane.refresh(model, 0)                                          # shown: follows the new event
    assert pane.rooms.sections[0][1].startswith('Rooms · last 50 iterations (it 12–61)')
    assert pane.events.toPlainText() == ''
    pane.tabs.setCurrentWidget(pane.events)
    assert 'it 61/' in pane.events.toPlainText()
    pane.refresh(model, 'round')
    pane.tabs.setCurrentWidget(pane.rooms_tab)
    assert pane.rooms.sections == [] and pane.room_charts == []


def test_the_web_card_of_a_family_shows_its_rooms(tmp_path, monkeypatch):
    """The web card has the Rooms tab's table and charts, and the success chart's note as its tooltip; a run without
    room metrics has none."""
    import time
    monkeypatch.setattr(gui, '_ROOM_NAMES', {})
    now = time.time()
    web_plan(tmp_path, '261207_001_lab', created=now, kind=gui.LAB_KIND,
             runs=[({'specialist': 'wallmaster@d3first', 'status': 'running'}, wallmaster_events()),
                   ({'specialist': 'zol', 'status': 'running'}, training_events(now - 30, 3))])
    cards = {card['name']: card for card in gui.WebState(tmp_path, machine=lambda: '', scan_every=0).refresh()['cards']}
    rooms = cards['wallmaster@d3first']['rooms']
    (kind, _, table), _ = rooms['sections']
    assert kind == 'table' and table[0][0] == 'room · door' and table[1][:2] == [['1x45 W', '#e7e9ee'],
                                                                                 ['100%', gui.C.ok.name()]]
    assert [chart['title'] for chart in rooms['charts']] == ['1x45 W', '7x0d W']
    assert rooms['charts'][0]['note'] == gui.ROOM_NOTE and rooms['charts'][0]['series'][0]['points'][-1] == [60, 1.0]
    success, = [chart for chart in cards['wallmaster@d3first']['charts'] if chart['key'] == 'success']
    assert success['note'] == gui.SUCCESS_NOTE and 'smoothed' in [s['label'] for s in success['series']]
    assert success['upper'] and not rooms['charts'][0]['upper']                     # '7x0d W', the owner's notation
    assert cards['zol']['rooms'] is None
    page = gui.web_page().decode()
    assert "kind === 'table'" in page and 'class="d-rooms"' in page and '<title>${esc(chart.note)}</title>' in page


def test_plan_alive_is_unknown_for_finished_and_other_host_plans():
    import time
    now = time.time()
    other = {**running_plan(os.getpid(), now), 'host': 'not-' + running_plan(0, now)['host']}
    finished = {**running_plan(os.getpid(), now), 'status': 'completed'}
    no_pid = {**running_plan(0, now), 'pid': None}
    assert gui.plan_alive(other) is None and gui.plan_alive(finished) is None and gui.plan_alive(no_pid) is None
    assert gui.plan_is_live(other)                  # can't be checked: counts as live
    assert not gui.plan_is_live(finished)
    assert gui.plan_is_live(running_plan(os.getpid(), now))


def test_a_plan_without_nice_shows_its_live_processs_niceness():
    """A plan written without ``nice`` (an experiment script, an older checkout) shows what its process runs at;
    a recorded niceness wins; a finished plan without one shows none."""
    import time
    plan = running_plan(os.getpid(), time.time())
    plan.pop('nice', None)
    assert gui.process_nice(os.getpid()) == os.nice(0) and gui.process_nice(2 ** 22 + 1) is None
    assert gui.plan_nice(plan) == os.nice(0)
    assert gui.plan_nice({**plan, 'nice': 15}) == 15
    assert gui.plan_nice({**plan, 'status': 'completed'}) is None


def test_a_real_process_and_its_plans_liveness(tmp_path):
    """A plan is live while its process runs and not once it is killed; unreadable and non-object plans are
    skipped."""
    import json
    import subprocess
    import sys
    import time
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    try:
        plan_dir, broken, listed = tmp_path / 'run', tmp_path / 'broken', tmp_path / 'listed'
        for folder in (plan_dir, broken, listed):
            folder.mkdir()
        (plan_dir / gui.PLAN_FILE).write_text(json.dumps(running_plan(child.pid, time.time())))
        (broken / gui.PLAN_FILE).write_text('{"status": "running", ')
        (listed / gui.PLAN_FILE).write_text('[1, 2]')
        scanner = gui.LiveScanner()
        assert scanner.live([broken, plan_dir, listed, tmp_path / 'missing']) == [plan_dir]
        assert gui.plan_alive(json.loads((plan_dir / gui.PLAN_FILE).read_text())) is True
    finally:
        child.kill()
        child.wait()
    assert gui.plan_alive(json.loads((plan_dir / gui.PLAN_FILE).read_text())) is False
    assert scanner.live([plan_dir]) == []       # the cached plan (same file) is checked again


def test_eval_chain_throughput_reads_runs_a_second():
    """The owner watches a chain's runs a second (the 250-run test: 0.7 runs/s), not episodes or seconds an
    episode; below one run a second, the seconds (minutes) a run takes (``fmt_rate``: never a number below one)."""
    start = {'event': 'chain_start', 'ts': 100.0, 'runs': 1000}
    running = {'start': start, 'result': None, 'progress': {'ts': 110.0, 'done': 250, 'runs': 1000}}
    assert gui.chain_speed(running) == '25 runs/s'
    slow = {'start': start, 'result': {'ts': 400.0, 'runs': 120}, 'progress': {'ts': 390.0, 'done': 119}}
    assert gui.chain_speed(slow) == '2.5 s/run'                         # the result's count and time once done
    assert gui.chain_speed({'start': start, 'result': {'ts': 110.0, 'runs': 60}, 'progress': None}) == '6 runs/s'
    assert gui.chain_speed({'start': start, 'result': {'ts': 400.0, 'runs': 250}, 'progress': None}) == '1.2 s/run'
    assert gui.chain_speed({'start': start, 'result': {'ts': 100.0 + 3e4, 'runs': 300}, 'progress': None}) == (
        '1.7 min/run')
    assert gui.chain_speed({'start': start, 'result': None, 'progress': None}) == ''
    # where a chain starts is its card's caption (its bar's label says only where the runs got to)
    segment = {'status': 'running', 'runs': 250, 'parallel': 10, 'start': None, 'result': None,
               'progress': {'done': 3, 'from_step': 6, 'to_step': 24, 'route_steps': 290}}
    assert gui.chain_caption(segment, 0.0)[0] == '250 runs · 10 parallel · from step 6'
    assert gui.chain_caption({**segment, 'progress': {**segment['progress'], 'from_step': 0}}, 0.0)[0] == (
        '250 runs · 10 parallel')


def test_window_title_names_a_few_running_plans_and_counts_the_rest():
    """Finished plans stay out of the title and many running ones are counted, so it stays short."""
    class Plan:
        def __init__(self, name, status, done):
            self.name, self._status, self._done = name, status, done

        def status(self):
            return self._status

        def fraction(self, now):
            return self._done

    finished = [Plan(f'old-{index}', 'completed', 1.0) for index in range(40)]
    assert gui.window_title(finished, 0.0) == 'Triforce training'
    assert gui.window_title(finished + [Plan('r72-ow', 'running', 0.5)], 0.0) == '50% r72-ow — Triforce training'
    many = [Plan(f'r23-pilot-{index}', 'running', 0.25) for index in range(30)]
    assert gui.window_title(finished + many, 0.0) == (
        '25% r23-pilot-0 · 25% r23-pilot-1 · 25% r23-pilot-2 · +27 more — Triforce training')


def test_machine_status_reads_cpu_gpu_and_load(tmp_path):
    stat = tmp_path / 'stat'
    stat.write_text("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3 4\n")
    first = gui.read_cpu_times(str(stat))
    assert first == (850, 1000)                     # idle + iowait, user..steal
    stat.write_text("cpu  400 0 150 1100 50 0 0 0 0 0\n")
    second = gui.read_cpu_times(str(stat))
    assert gui.cpu_percent(first, second) == pytest.approx(400 / 700 * 100)
    assert gui.cpu_percent(None, second) is None and gui.cpu_percent(second, second) is None
    assert gui.read_cpu_times(str(tmp_path / 'missing')) is None
    assert gui.parse_gpu_utilization("22\n40\n") == 31.0
    assert gui.parse_gpu_utilization("NVIDIA-SMI has failed\n") is None
    assert gui.machine_text(63.4, 22.0, (14.21, 12.8, 11.0)) == "CPU 63%    GPU 22%    load 14.2 12.8 11.0"
    assert gui.machine_text(None, None, None) == "CPU –    GPU –    load –"


def test_no_top_bar_and_a_finished_folder_leaves_by_itself_an_hour_after(qapp, tmp_path, monkeypatch):
    """The owner, Dec 18: the window shows what runs now and nothing else.  It opens on the Jobs / Run plan tabs (no
    folder picker, no Open, no 'Clear finished', no 'Skip startup'); a folder no job owns (a run started at a
    terminal) is listed while it runs and under 'finished' once it ended, and leaves by itself ``RECENT_SECONDS``
    after; one that ended before the window saw it run never shows; a training that starts later appears."""
    import json
    import time
    from PySide6.QtWidgets import QCheckBox, QComboBox, QPushButton  # pylint: disable=import-outside-toplevel
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)

    def plan(name, status='running'):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / gui.PLAN_FILE).write_text(json.dumps(
            {**running_plan(os.getpid(), time.time()), 'status': status, 'name': name, 'runs': []}))
        return tmp_path / name

    old, done, live = plan('261112_001_old', 'completed'), plan('261112_002_done'), plan('261112_003_live')
    window = gui.Window(tmp_path)
    try:
        assert window.centralWidget().layout().itemAt(0).widget() is window.page_tabs     # the tabs come first
        assert not window.findChildren(QCheckBox) and not window.findChildren(QPushButton)
        assert all(window.run_plan.isAncestorOf(combo) for combo in window.findChildren(QComboBox))
        assert window._shown() == [live, done]
        plan(done.name, 'completed')
        window._scan_and_update()
        assert window._shown() == [live, done] and window._heading_at == 1      # finished, still shown
        freeze_gui_clock(monkeypatch, time.time() + gui.RECENT_SECONDS + 5)
        window._scan_and_update()
        assert window._shown() == [live] and window.finished_heading.isHidden()   # an hour on: gone by itself
        new = plan('261112_004_new')
        window._scan_and_update()
        assert window._shown() == [new, live] and old not in window._shown()
    finally:
        window.close()
        window.deleteLater()


def test_nothing_shown_while_nothing_runs_and_a_training_that_starts_appears(qapp, tmp_path, monkeypatch):
    """With no live training the window shows nothing (``EMPTY_TEXT``); a training that starts appears, stays under
    'finished' once it ended, and an hour later is gone: the charts, evaluation, log and events emptied, not left
    stale, and the next run fills them again."""
    import json
    import time
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)

    def plan(name, status='running'):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / gui.PLAN_FILE).write_text(json.dumps(
            {**running_plan(os.getpid(), time.time()), 'status': status, 'name': name, 'runs': []}))
        return tmp_path / name

    plan('261112_001_old', 'completed')
    window = gui.Window(tmp_path)
    try:
        assert window._shown() == [] and gui.EMPTY_TEXT == 'nothing is running'   # nothing running, nothing shown
        live = plan('261112_002_live')
        window._scan_and_update()
        assert window._shown() == [live]
        plan(live.name, 'completed')
        window._scan_and_update()
        assert window._shown() == [live]                                # finished, kept for the hour
        detail = window.detail
        window.poll(force=True)
        assert live.name in detail.title.text() and detail.log.toPlainText() != ''
        freeze_gui_clock(monkeypatch, time.time() + gui.RECENT_SECONDS + 5)
        window._scan_and_update()
        assert window._shown() == []
        # nothing shown: the charts, evaluation, log and events are emptied, not left stale
        assert detail.title.text() == '' and detail.log.toPlainText() == '' and detail.events.toPlainText() == ''
        assert detail.summary.sections == [] and detail.evaluation.sections == []
        assert all(not chart.series for chart in detail.charts.values())
        fresh = plan('261112_003_fresh')                                # the next run fills them again
        window._scan_and_update()
        assert window._shown() == [fresh] and fresh.name in detail.title.text()
    finally:
        window.close()
        window.deleteLater()


# ------------------------------------------------------------------------------------------------ evaluation batches

def test_outcome_counts_carry_their_share_of_the_evaluation():
    assert gui.fmt_count_share(108, 1000) == '108× (10.8%)'
    assert gui.fmt_count_share(4, 0) == '4×'
    rows = gui.failure_rows({'3:0x59 darknut death': 10, '3:0x59 darknut stuck': 108}, 1000)
    assert [(key, text) for key, _, text, _ in rows] == [('3:0x59 darknut stuck', '108× (10.8%)'),
                                                         ('3:0x59 darknut death', '10× (1.0%)')]
    assert rows[0][1] == pytest.approx(0.108)
    # a family evaluation: per start room and ending, of all its episodes
    ev = {'episodes': 300, 'by_room_failures': {'3:0x59': {'episodes': 100, 'failures': {'death': 6, 'timeout': 0}},
                                                '3:0x5b': {'episodes': 200, 'failures': {}}}}
    assert gui.eval_failures(ev) == {'3:0x59 death': 6}
    assert gui.failure_rows(gui.eval_failures(ev), ev['episodes'])[0][2] == '6× (2.0%)'


def test_a_clip_familys_evaluation_shows_each_switch_state():
    assert gui.clips_sections({'success_rate': 0.8}) == []      # no split: nothing extra
    ev = {'clips': 'both', 'by_clips': {
        'off': {'episodes': 100, 'success_rate': 0.6, 'health_change': -1.25,
                'by_room': {'4:0x31': 0.5, '4:0x30': 0.7}},
        'on': {'episodes': 200, 'success_rate': 0.9, 'health_change': -0.5, 'by_room': {'4:0x31': 0.9}}}}
    (kind, title, rows), (_, rooms_title, rooms) = gui.clips_sections(ev)
    assert (kind, title) == ('bars', 'Clips switch (evaluated: both)')
    assert [(label, rate, text) for label, rate, text, _ in rows] == [
        ('clips on', 0.9, '90% of 200 · net -0.5 ♥'), ('clips off', 0.6, '60% of 100 · net -1.2 ♥')]
    assert rooms_title == 'By start room · clips on / off'
    assert [label for label, *_ in rooms] == ['4:0x30 off', '4:0x31 on', '4:0x31 off']
    # an evaluation of one switch state: its row, no per-room split
    (_, title, rows), = gui.clips_sections({'by_clips': {'off': ev['by_clips']['off']}})
    assert title == 'Clips switch (evaluated: off)' and len(rows) == 1
    progress = {'event': 'progress', 'iteration': 3, 'iterations': 10, 'steps': 1000, 'sps': 50,
                'metrics': {'success_rate': 0.5, 'clips/on/success_rate': 0.75, 'clips/off/success_rate': 0.25}}
    assert 'clips on 75% / off 25%' in gui.describe(progress)
    # A run that plays clips off in a stray episode or two (the generation: clips always on) shows no split; half
    # and half does.
    rare = {'success_rate': 0.98, 'clips/on/success_rate': 0.98, 'clips/on/episodes': 368,
            'clips/off/success_rate': 1.0, 'clips/off/episodes': 2}
    assert 'clips' not in gui.describe({**progress, 'metrics': rare})
    half = {**rare, 'clips/off/episodes': 368}
    assert 'clips on 98% / off 100%' in gui.describe({**progress, 'metrics': half})


def test_an_evaluations_act_mode_and_decision_statistics_show():
    """Round 23 on the merged tree: the ``eval`` event's ``act`` and ``risk`` (``variety.risk`` per episode)."""
    assert gui.decisions_section({'act': 'sample'}) == []      # an evaluation from before the decision records
    ev = {'act': 'temperature:0.75+relax:16',
          'risk': {'decisions': 400, 'episodes': 4, 'decisions_per_episode': 100.0, 'low1_per_episode': 0.25,
                   'low1_hit_rate': 0.5, 'low1_death_rate': None, 'low5_per_episode': 1.5, 'low5_hit_rate': 0.1,
                   'hit_rate': 0.05, 'act_entropy_per_decision': 0.42}}
    (kind, title, lines), = gui.decisions_section(ev)
    assert (kind, title) == ('text', 'Decisions · act temperature:0.75+relax:16')
    assert [text for text, _ in lines] == [
        'moves <1% 0.25/episode · followed by a hit 50%, a death –',
        'moves <5% 1.50/episode · followed by a hit 10% (every move 5%)',
        'acting entropy 0.42 per decision · 100 decisions/episode']


def write_batch(folder, pid, created):
    """A batch folder: d3 (chain) finished, family running, d4 (chain) and goriya pending."""
    import json
    folder.mkdir(parents=True)
    runs = [{'index': 0, 'name': 'd3', 'kind': 'chain', 'events': 'd3.jsonl', 'total': 10, 'status': 'ok',
             'chain_runs': 10, 'chain_successes': 2, 'chain_success_rate': 0.2, 'chain_target': '0:0x74',
             'chain_arrived': 4, 'chain_arrival_rate': 0.4, 'wall_seconds': 30.0},
            {'index': 1, 'name': 'darknut-argmax', 'kind': 'eval', 'specialist': 'darknut', 'events': 'dk.jsonl',
             'total': 400, 'status': 'evaluating'},
            {'index': 2, 'name': 'd4', 'kind': 'chain', 'events': 'd4.jsonl', 'total': 10, 'status': 'pending'},
            {'index': 3, 'name': 'goriya', 'kind': 'eval', 'specialist': 'goriya', 'events': 'goriya.jsonl',
             'total': 300, 'status': 'pending'}]
    (folder / gui.PLAN_FILE).write_text(json.dumps({**running_plan(pid, created), 'name': 'r71 evals',
                                                     'kind': 'eval-batch', 'nice': 15, 'runs': runs}))
    now = created + 10
    lines = [{'event': 'chain_start', 'ts': now - 40, 'runs': 10},
             {'event': 'chain_progress', 'ts': now - 20, 'done': 5, 'runs': 10, 'successes': 1},
             {'event': 'chain', 'ts': now - 10, 'runs': 10, 'successes': 2, 'success_rate': 0.2,
              'failures': {'3:0x59 darknut stuck': 5, '4:0x13 boss-gleeok death': 3}, 'errors': []},
             {'event': 'end', 'ts': now - 10, 'status': 'ok', 'chain_runs': 10, 'chain_successes': 2,
              'chain_success_rate': 0.2, 'chain_target': '0:0x74', 'chain_arrived': 4, 'chain_arrival_rate': 0.4,
              'wall_seconds': 30.0}]
    (folder / 'd3.jsonl').write_text(''.join(json.dumps(line) + '\n' for line in lines))
    lines = [{'event': 'eval_start', 'ts': now - 5, 'episodes': 400},
             {'event': 'eval_progress', 'ts': now - 1, 'done': 100, 'episodes': 400, 'success_rate': 0.9}]
    (folder / 'dk.jsonl').write_text(''.join(json.dumps(line) + '\n' for line in lines))


def test_a_batch_plan_becomes_one_row_per_evaluation(qapp, tmp_path):
    import time
    folder = tmp_path / '261113_001_r71-evals'
    write_batch(folder, os.getpid(), time.time())
    model = gui.Training(folder)
    model.poll()
    assert model.is_batch and model.name == 'r71 evals'
    assert [run.name for run in model.runs] == ['d3', 'darknut-argmax', 'd4', 'goriya']
    assert [run.kind for run in model.runs] == ['chain', 'eval', 'chain', 'eval']
    assert model.statuses() == ['ok', 'evaluating', 'pending', 'pending']
    d3, darknut, d4, goriya = model.runs
    now = time.time()
    assert d3.eval_rate() == 0.4 and d3.eval_rate_label() == 'arrive' and d3.eval_episodes() == 10
    assert darknut.eval_done() == (100, 400) and darknut.fraction(now, 'evaluating') == 0.25
    assert d4.eval_done() == (0, 10) and goriya.eval_rate() is None
    assert model.fraction(now) == pytest.approx((1 + 0.25) / 4)
    assert model.active_index() == 1
    assert gui.batch_headline(d3) == 'arrive 4/10 = 40.0% · end 2/10 = 20.0%'
    assert gui.batch_headline(d3, compact=True) == 'arrive 40.0% · end 20.0%'
    assert gui.row_numbers(darknut, 'evaluating') == '100 / 400 episodes'
    assert gui.row_numbers(d3, 'ok') == '10 runs'
    assert gui.row_phase(d4, 'pending', now) == 'waiting'
    assert gui.row_phase(darknut, 'evaluating', now).startswith('eval 100/400 episodes')
    assert gui.row_phase(d3, 'ok', now) == 'done · 30s'
    sections = gui.chain_sections(d3.chain_result())
    assert sections[0][2][0][:1] == ('arrived 0:0x74',) and sections[0][2][1][2] == '2/10'
    assert sections[1][1] == 'Chain failures (share of all 10 runs)'
    assert [text for _, _, text, _ in sections[1][2]] == ['5× (50.0%)', '3× (30.0%)']
    assert model.batch_eta(now) is None              # no family evaluation has finished: no pace for goriya


def test_a_batch_shows_in_the_window(qapp, tmp_path, monkeypatch):
    import time
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    folder = tmp_path / '261113_001_r71-evals'
    write_batch(folder, os.getpid(), time.time())
    window = gui.Window(tmp_path)                       # the batch runs: the window lists it
    try:
        view = window.findChildren(gui.FolderView)[0]
        assert len(view.rows) == 4 and not view.chain_card.isVisible()
        window.select(view, 0)
        sections = window.detail.evaluation.sections
        assert sections[1][1] == 'Chain failures (share of all 10 runs)'
        window.select(view, 'round')
        assert window.detail.evaluation.sections[0][1] == 'Evaluations'
        assert [row[2] for row in window.detail.evaluation.sections[0][2]][:3] == [
            'arrive 4/10 = 40.0% · end 2/10 = 20.0%', 'evaluating', 'pending']
    finally:
        window.close()
        window.deleteLater()


def test_the_path_argument_is_a_logs_root_never_one_folder(tmp_path):
    """The GUI shows what runs now (the owner, Dec 18): its argument names a logs root; a log folder (one with its
    plan) is refused with what it is, never opened alone."""
    folder = tmp_path / '261113_001_r71-evals'
    write_batch(folder, os.getpid(), time_now())
    assert gui.logs_root(str(tmp_path)) == tmp_path.resolve()
    with pytest.raises(ValueError, match='is a log folder'):
        gui.logs_root(str(folder))


# ------------------------------------------------------------------------------------- the job queue's other checkouts

def time_now():
    import time
    return time.time()


def freeze_gui_clock(monkeypatch, now: float):
    """The GUI's clock (its module's ``time.time``) held at ``now``: a card's elapsed seconds are those the test
    wrote, however long the window takes to build beside seven other tests (it once drew 'RUNNING tools 31s' for a
    job admitted 30 s before the test's ``now``).  Python's own ``time`` is untouched."""
    import time

    class Frozen:
        def __getattr__(self, name):
            return getattr(time, name)

        @staticmethod
        def time():
            return now

    monkeypatch.setattr(gui, 'time', Frozen())


def checkout_job(queue, checkout, branch, name, *, status='running', admitted_ts=None, finished_ts=None):
    """A job of another checkout: its log folder (``<checkout>/logs/<name>``, a plan naming the checkout) and its row
    in the queue, which records the folder (as ``jobs.record_plan``); (its key, its folder)."""
    import json
    folder = checkout / 'logs' / name
    folder.mkdir(parents=True)
    plan = {**running_plan(os.getpid(), time_now()), 'status': 'running' if status == 'running' else 'completed',
            'name': name, 'kind': 'train', 'runs': [], 'finished': iso(finished_ts) if finished_ts else None,
            'checkout': str(checkout), 'branch': branch}
    (folder / gui.PLAN_FILE).write_text(json.dumps(plan))
    times = {} if admitted_ts is None else {'admitted_ts': admitted_ts}
    job = queue.add(subtask=name, status=status, kind='train', checkout=str(checkout), branch=branch,
                    log_dir=str(folder), plan=str(folder / gui.PLAN_FILE), finished_ts=finished_ts,
                    exit_code=None if status == 'running' else 0, **times)
    return gui.job_key({'id': job}), folder


def test_currently_running_lists_jobs_of_other_checkouts(qapp, tmp_path, monkeypatch, queue):
    """Jobs of two other worktrees: the live one in the Jobs list with its folder under its header, the finished one
    under the 'finished' heading (its card names its checkout and branch), gone by itself ``RECENT_SECONDS`` after
    it ended."""
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    assert gui.checkout_label({'checkout': str(tmp_path / 'wt-b'), 'branch': 'clips'}) == 'wt-b · clips'
    assert gui.checkout_label({}) == ''
    live, live_dir = checkout_job(queue, tmp_path / 'triforce-a', 'main', '261113_001_live')
    done, done_dir = checkout_job(queue, tmp_path / 'triforce-b', 'clips', '261113_002_done', status='completed',
                                  finished_ts=time_now() - 60)
    (tmp_path / 'gui-root').mkdir()
    window = gui.Window(tmp_path / 'gui-root')
    try:
        assert window._shown() == [live, done]
        assert window._heading_at == 1 and not window.finished_heading.isHidden()
        views = {view.key: view for view in window.views}
        assert views[live].model.dir == live_dir and views[done].model.dir == done_dir
        done_box = one_box(views[done])
        assert pill_texts(done_box)[0] == 'COMPLETED' and fact_texts(done_box)[0].startswith('after ')
        assert gui.checkout_label(views[done].model.plan) == 'triforce-b · clips'
        freeze_gui_clock(monkeypatch, time_now() - 60 + gui.RECENT_SECONDS + 5)
        window._scan_and_update()
        assert window._shown() == [live] and window.finished_heading.isHidden()   # an hour after it ended
    finally:
        window.close()
        window.deleteLater()


def test_currently_running_orders_by_admission_and_by_end_not_by_folder_name(qapp, tmp_path, monkeypatch, queue):
    """The job that began to run last is on top whatever its folder is called (each checkout numbers its own
    folders); the finished ones follow in the order they ended, the last one first."""
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    now = time_now()
    a, b = tmp_path / 'triforce-a', tmp_path / 'triforce-b'
    first, _ = checkout_job(queue, a, 'main', '261113_009_first', admitted_ts=now - 600)
    second, _ = checkout_job(queue, b, 'clips', '261113_001_second', admitted_ts=now - 300)
    early, _ = checkout_job(queue, a, 'main', '261113_007_ended-early', status='completed', finished_ts=now - 600)
    late, _ = checkout_job(queue, b, 'clips', '261113_003_ended-late', status='completed', finished_ts=now - 60)
    (tmp_path / 'gui-root').mkdir()
    window = gui.Window(tmp_path / 'gui-root')
    try:
        assert window._shown() == [second, first, late, early] and window._heading_at == 2
        # a job that starts now is added at the top; the rest keeps its order
        third, _ = checkout_job(queue, a, 'main', '261113_005_third', admitted_ts=time_now())
        window._scan_and_update()
        assert window._shown() == [third, second, first, late, early] and window._heading_at == 3
    finally:
        window.close()
        window.deleteLater()


# ------------------------------------------------------------------------------------------------------- the web view

def write_events(path, events):
    import json
    path.write_text(''.join(json.dumps(event) + '\n' for event in events))


def training_events(start, iterations, *, end=None):
    """A training run's events: start at ``start``, one progress event a second, an ``end`` event at ``end``."""
    events = [{'event': 'start', 'ts': start, 'target_steps': 1000, 'target_iterations': 10, 'start_iteration': 0,
               'start_steps': 0, 'steps_per_update': 100, 'stop_success': 0.95}]
    for i in range(1, iterations + 1):
        events.append({'event': 'progress', 'ts': start + i, 'iteration': i, 'steps': 100 * i, 'sps': 100.0,
                       'eta': 10.0 - i, 'metrics': {'success_rate': 0.1 * i, 'balanced_success_rate': 0.09 * i,
                                                     'reward/total': float(i), 'clips/on/success_rate': 0.5}})
    if end is not None:
        events.append({'event': 'end', 'ts': end, 'status': 'ok'})
    return events


def web_plan(root, name, *, created, pid=None, status='running', finished=None, runs=(), kind='round', extra=None):
    """A log folder: its plan (``runs``: (entry, events) pairs, each run's events in ``<name>.jsonl``; ``extra``: more
    top-level plan keys)."""
    import json
    folder = root / name
    folder.mkdir(exist_ok=True)
    entries = []
    for index, (entry, events) in enumerate(runs):
        entries.append({'index': index, **entry})
        if events is not None:
            write_events(folder / f"{entry.get('name') or entry['specialist']}.jsonl", events)
    plan = {**running_plan(pid or os.getpid(), created), 'status': status, 'name': name, 'kind': kind,
            'finished': iso(finished) if finished else None, 'runs': entries, **(extra or {})}
    (folder / gui.PLAN_FILE).write_text(json.dumps(plan))
    return folder


def test_web_snapshot_shows_running_runs_on_top_and_expires_finished_ones(tmp_path):
    import subprocess
    import time
    now = time.time()
    clock = [now]
    state = gui.WebState(tmp_path, clock=lambda: clock[0], machine=lambda: 'CPU 5%', scan_every=0)
    # A live plan is created after its process started (plan_alive refuses a reused pid); the runs' own times
    # come from their events.
    me = gui.process_started(os.getpid())
    # a round: ow-start done 30 s ago, ow-octorok training since 20 s ago, goriya queued
    round_dir = web_plan(tmp_path, '261114_001_round', created=me, runs=[
        ({'specialist': 'ow-start', 'status': 'ok'}, training_events(now - 200, 10, end=now - 30)),
        ({'specialist': 'ow-octorok', 'status': 'running'}, training_events(now - 20, 4)),
        ({'specialist': 'goriya', 'status': 'pending'}, None)])
    (round_dir / 'ow-octorok.log').write_text(''.join(f'line {i}\n' for i in range(20)))
    # an evaluation batch: zol evaluated from 4 s to 2 s ago, darknut running since 5 s ago
    web_plan(tmp_path, '261114_002_batch', created=me + 0.5, kind='eval-batch', runs=[
        ({'name': 'darknut', 'kind': 'eval', 'specialist': 'darknut', 'events': 'darknut.jsonl', 'total': 400,
          'status': 'evaluating'},
         [{'event': 'eval_start', 'ts': now - 5, 'episodes': 400},
          {'event': 'eval_progress', 'ts': now - 1, 'done': 100, 'episodes': 400, 'success_rate': 0.9}]),
        ({'name': 'zol', 'kind': 'eval', 'specialist': 'zol', 'events': 'zol.jsonl', 'total': 400, 'status': 'ok',
          'started': iso(now - 4), 'finished': iso(now - 2)}, None)])
    # a round that ended an hour ago, and one whose process is about to die
    web_plan(tmp_path, '261113_009_old', created=now - 7200, status='completed', finished=now - 3600, runs=[
        ({'specialist': 'zol', 'status': 'ok'}, training_events(now - 7200, 10, end=now - 3600))])
    child = subprocess.Popen(['sleep', '60'])
    try:
        web_plan(tmp_path, '261114_003_dies', created=max(time.time(), me + 1), pid=child.pid, runs=[
            ({'specialist': 'vire', 'status': 'running'}, training_events(now - 50, 3))])
        snapshot = state.refresh()
        # the running ones on top, newest start first; then the ended ones, newest end first (zol started after
        # everything else, and ended: below every running card)
        ids = [card['id'] for card in snapshot['cards']]
        assert ids == [f"{tmp_path}/261114_002_batch#0", f"{tmp_path}/261114_001_round#1",
                       f"{tmp_path}/261114_003_dies#0", f"{tmp_path}/261114_002_batch#1",
                       f"{tmp_path}/261114_001_round#0"]
        batch, octorok, vire, zol, start = snapshot['cards']
        assert [card['active'] for card in snapshot['cards']] == [True, True, True, False, False]
        assert zol['status'] == 'ok' and zol['expires_in'] == pytest.approx(58)
        assert start['status'] == 'ok' and start['expires_in'] == pytest.approx(30)
        assert octorok['status'] == 'training' and octorok['expires_in'] is None
        assert octorok['numbers'] == '400 / 1.0k' and octorok['phase'] == 'training · it 4/10'
        assert octorok['clips'] == 'clips on 50%' and octorok['plan'] == '261114_001_round'
        assert [chart['key'] for chart in octorok['charts']] == list(gui.CHARTS)
        success = octorok['charts'][0]
        assert success['overlay'].startswith('Ignoring startup') and success['series'][0]['label'] == 'success'
        assert octorok['log'] == [f'line {i}' for i in range(5, 20)] and octorok['log_name'] == 'ow-octorok.log'
        assert batch['numbers'] == '100 / 400 episodes' and batch['charts'] == [] and batch['summary']
        assert batch['eval'][0][1] == 'Evaluation (running)'
        assert snapshot['machine'] == 'CPU 5%'
        plans = {plan['plan']: plan for plan in snapshot['plans']}
        assert list(plans) == ['261114_003_dies', '261114_002_batch', '261114_001_round']   # newest plan first
        assert plans['261114_001_round']['queued'] == ['goriya'] and plans['261114_002_batch']['queued'] == []
        assert 'goriya' not in [card['name'] for card in snapshot['cards']]          # pending: queued line only

        child.kill()
        child.wait()                                    # the process dies: its run is 'process gone' from now on
        clock[0] = now + 31                             # ow-start ended 61 s ago
        snapshot = state.refresh()
        cards = {card['id']: card for card in snapshot['cards']}
        assert f"{tmp_path}/261114_001_round#0" not in cards
        vire = cards[f"{tmp_path}/261114_003_dies#0"]
        assert vire['status'] == 'lost' and not vire['active'] and vire['expires_in'] == pytest.approx(60)
        assert '261114_003_dies' not in [plan['plan'] for plan in snapshot['plans']]
    finally:
        child.kill()
        child.wait()

    # the round finishes: ow-octorok's card stays 60 s with its final figures, the round's line goes
    web_plan(tmp_path, '261114_001_round', created=me, status='completed', finished=now + 31, runs=[
        ({'specialist': 'ow-start', 'status': 'ok'}, training_events(now - 200, 10, end=now - 30)),
        ({'specialist': 'ow-octorok', 'status': 'ok'}, training_events(now - 20, 10, end=now + 31)),
        ({'specialist': 'goriya', 'status': 'pending'}, None)])
    clock[0] = now + 50
    snapshot = state.refresh()
    cards = {card['id']: card for card in snapshot['cards']}
    octorok = cards[f"{tmp_path}/261114_001_round#1"]
    assert octorok['status'] == 'ok' and octorok['expires_in'] == pytest.approx(41)
    assert octorok['numbers'] == '1.0k / 1.0k' and octorok['fraction'] == 1.0
    assert [plan['plan'] for plan in snapshot['plans']] == ['261114_002_batch']
    clock[0] = now + 91.5                               # 60.5 s after the round ended, 60.5 s after vire was seen gone
    snapshot = state.refresh()
    assert [card['id'] for card in snapshot['cards']] == [f"{tmp_path}/261114_002_batch#0"]
    assert tmp_path / '261114_001_round' not in state.models     # let go, not read again
    # a server started now never shows what ended before it
    fresh = gui.WebState(tmp_path, clock=lambda: clock[0], machine=lambda: '', scan_every=0)
    assert [card['id'] for card in fresh.refresh()['cards']] == [f"{tmp_path}/261114_002_batch#0"]


def test_web_snapshot_with_nothing_running(tmp_path):
    import time
    now = time.time()
    web_plan(tmp_path, '261113_009_old', created=now - 7200, status='completed', finished=now - 3600, runs=[
        ({'specialist': 'zol', 'status': 'ok'}, training_events(now - 7200, 10, end=now - 3600))])
    snapshot = gui.WebState(tmp_path, machine=lambda: '', scan_every=0).refresh()
    assert snapshot['cards'] == [] and snapshot['plans'] == []


def test_web_snapshot_shows_a_standalone_eval_chain(tmp_path):
    """A chain whose stream has no tally (written before it): its wins blue, the other runs it finished red."""
    import time
    now = time.time()
    folder = web_plan(tmp_path, '261114_004_eval-chain', created=now, kind='chain')
    write_events(folder / 'round.jsonl', [
        {'event': 'chain_start', 'ts': now - 20, 'runs': 10, 'parallel': 5},
        {'event': 'chain_progress', 'ts': now - 10, 'done': 4, 'runs': 10, 'successes': 3}])
    plan = gui.json.loads((folder / gui.PLAN_FILE).read_text())
    (folder / gui.PLAN_FILE).write_text(gui.json.dumps({**plan, 'events': 'round.jsonl', 'chain_runs': 10}))
    card, = gui.WebState(tmp_path, clock=lambda: now, machine=lambda: '', scan_every=0).refresh()['cards']
    assert card['kind'] == 'eval-chain' and card['status'] == 'running' and card['active']
    assert card['outcomes'] == {'total': 10, 'done': 4, 'label': '3 reached the end',
                                'parts': [[3, gui.css_color(gui.C.ok)],
                                          [1, gui.css_color(gui.with_alpha(gui.C.bad, 170))]]}
    assert card['bar_label'] == '4/10 runs · 3 reached the end' and card['tally'] is None    # the chain card's
    assert card['numbers'] == '4 / 10 runs' and card['speed'] == '2.5 s/run' and card['eta'] == '5s'


def fetch(url):
    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.status, response.headers.get('Content-Type'), response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get('Content-Type'), error.read()


def test_web_server_serves_the_page_and_the_snapshot_and_nothing_else(tmp_path):
    import json
    import time
    now = time.time()
    web_plan(tmp_path, '261114_001_round', created=now, runs=[
        ({'specialist': 'ow-start', 'status': 'running'}, training_events(now - 20, 12))])
    state = gui.WebState(tmp_path, clock=lambda: now, machine=lambda: 'CPU 1%', scan_every=0)
    server = gui.WebServer(state, '127.0.0.1', 0)
    server.start(poll=False)
    try:
        base = f"http://127.0.0.1:{server.port}"
        status, kind, body = fetch(f"{base}/api/state")
        assert status == 200 and json.loads(body)['loading']           # before the first snapshot
        snapshot = state.refresh()
        status, kind, body = fetch(f"{base}/api/state")
        assert status == 200 and kind.startswith('application/json') and json.loads(body) == snapshot
        assert [card['name'] for card in snapshot['cards']] == ['ow-start']
        status, kind, body = fetch(f"{base}/?anything=1")
        assert status == 200 and kind.startswith('text/html') and b'<title>Triforce training</title>' in body
        assert gui.C.ok.name().encode() in body                        # the window's palette
        assert b'const INITIAL = {' in body and b'"name":"ow-start"' in body     # first paint has the cards
        for path in ('/nope', '/api', '/api/state/x', '/training.json', '/../logs', '/261114_001_round/'):
            assert fetch(f"{base}{path}")[0] == 404, path
    finally:
        server.stop()


def test_a_taken_port_stops_a_second_gui(tmp_path, monkeypatch, capsys):
    """The web view is on unless --no-web: a second training-gui on the same port says so in one line and exits 1,
    with or without a window; --no-web starts the window without it."""
    import socket
    taken = socket.socket()
    taken.bind(('127.0.0.1', 0))
    taken.listen()
    port = taken.getsockname()[1]
    try:
        with pytest.raises(OSError):
            gui.WebServer(gui.WebState(tmp_path, machine=lambda: ''), '127.0.0.1', port)

        class App:
            def __init__(self, _argv): pass
            def setApplicationName(self, _name): pass
            def exec(self): return 0

        shown = []
        monkeypatch.setattr(gui, 'QApplication', App)
        monkeypatch.setattr(gui, 'apply_theme', lambda app: None)
        monkeypatch.setattr(gui, 'Window',
                            lambda root, loads: type('W', (), {'show': lambda _: shown.append(1)})())
        args = ['--web-host', '127.0.0.1', '--web-port', str(port), str(tmp_path)]
        for mode in (['--web-only'], []):
            assert gui.main([*mode, *args]) == 1 and shown == []
            err = capsys.readouterr().err
            assert err.count('\n') == 1 and f'127.0.0.1:{port}' in err and '--no-web' in err
        assert gui.main(['--no-web', *args]) == 0 and shown == [1]
        assert capsys.readouterr().err == ''
    finally:
        taken.close()


def test_web_only_runs_without_a_display(tmp_path):
    """A child process with no display at all (no DISPLAY, WAYLAND_DISPLAY or QT_QPA_PLATFORM) serves the page."""
    import json
    import subprocess
    import sys
    env = {key: value for key, value in os.environ.items()
           if key not in ('DISPLAY', 'WAYLAND_DISPLAY', 'QT_QPA_PLATFORM')}
    assert env[gui.jobqueue.QUEUE_DIR_ENV]                          # the test's own queue, empty
    (tmp_path / 'logs').mkdir()
    child = subprocess.Popen([sys.executable, str(ROOT / 'training-gui.py'), '--web-only', '--web-host', '127.0.0.1',
                              '--web-port', '0', str(tmp_path / 'logs')], env=env, stdout=subprocess.PIPE, text=True)
    try:
        line = child.stdout.readline()
        assert line.startswith('training-gui: web view at http://127.0.0.1:'), line
        base = line.split(' at ', 1)[1].strip().rstrip('/')
        assert fetch(f"{base}/")[0] == 200
        status, _, body = fetch(f"{base}/api/state")
        assert status == 200 and 'cards' in json.loads(body)      # the machine's real runs, if any: not checked
    finally:
        child.terminate()
        child.wait(timeout=10)


# ---------------------------------------------------------------------------------------------------- the job queue

def test_queue_listing_orders_live_jobs_by_admission_and_line_and_ended_ones_by_end(queue):
    """The Jobs list's jobs (``read_queue`` + ``queue_listing``, the window's and the web view's): the running
    ones, the one admitted last first; the queued ones of each lane in the order they start, with their place (the
    jobs lane by score, ``estimate - 0.5 x seconds waited``; the tools lane first come, first served); then the ones
    that ended in the last hour, the last one first.  A live job whose wrapper is gone is marked dead (its end is
    when the GUI found it); one that ended over an hour ago is not read."""
    now = float(int(time_now()))
    queue.add(subtask='old', admitted_ts=now - 900)
    queue.add(subtask='new', admitted_ts=now - 60)
    queue.add(subtask='long', status='queued', queued_ts=now - 600, estimate=4800.0)     # 4800 - 300 = 4500
    queue.add(subtask='short', status='queued', queued_ts=now - 60, estimate=300.0)      # 300 - 30 = 270
    queue.add(subtask='patient', status='queued', queued_ts=now - 6000, estimate=2400.0)  # 2400 - 3000 = -600
    tools = {'verb': 'build', 'kind': 'build', 'lane': gui.jobqueue.TOOLS_LANE, 'status': 'queued'}
    queue.add(subtask='build-late', queued_ts=now - 30, **tools)
    queue.add(subtask='build-early', queued_ts=now - 90, **tools)
    queue.add(subtask='done', status='completed', exit_code=0, finished_ts=now - 600)
    queue.add(subtask='failed', status='failed', exit_code=1, finished_ts=now - 60)
    queue.add(subtask='ancient', status='completed', exit_code=0, finished_ts=now - gui.RECENT_SECONDS - 60)
    queue.gone(queue.add(subtask='dies', admitted_ts=now - 30))
    jobs, _, _ = gui.read_queue(now)
    live, ended = gui.queue_listing(jobs, now)
    assert [(job['subtask'], place) for job, place in live] == [
        ('new', None), ('old', None), ('patient', 1), ('short', 2), ('long', 3), ('build-early', 1),
        ('build-late', 2)]
    assert [(job['subtask'], job['status']) for job in ended] == [('dies', 'dead'), ('failed', 'failed'),
                                                                   ('done', 'completed')]
    assert ended[0]['finished_ts'] == now


def test_a_jobs_card_draws_its_progress_with_widgets_in_the_window_and_the_web_view(qapp, tmp_path, monkeypatch,
                                                                                     queue):
    """Each job of the queue is listed by its card (``job_view``), the same in the window and the web view, its
    progress drawn with widgets and never as a text bar (the owner, Nov 23: the 250 test "printing out essentially a
    tqdm progress bar"): who asked for it, its description, its state (RUNNING in its place against its estimate,
    OVERRUN past twice the estimate, queued with its place in line, or how it ended), a progress bar a counter with
    its rate and time left (a counter without a total: its number and rate), its steps each with its state, 'no
    progress reported' for a running job that reports nothing, then its verb, kind, branch and command.  Running in
    the running colour, queued in the queued purple, overrun in the warning colour; the ended ones under
    'finished'.  A job without a log folder is drawn from its row alone."""
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    now = float(int(time_now()))
    freeze_gui_clock(monkeypatch, now)
    chain = queue.add(agent='Dark39b', task='r40', subtask='d3-route', description='Evaluates r40 on the d3 route.',
                      kind='chain', command=['python', '-m', 'triforce', 'eval-chain', '--runs', '250'],
                      admitted_ts=now - 725, estimate=2400.0,
                      progress={'runs': {'done': 120, 'total': 250, 'unit': 'runs', 'rate': 2.0, 'ts': now}})
    counter = queue.add(subtask='counter', kind='train', place='express-1', admitted_ts=now - 120, estimate=300.0,
                        progress={'steps': {'done': 1234, 'total': None, 'unit': 'steps', 'rate': 45.2, 'ts': now}})
    overrun = queue.add(subtask='overrun', admitted_ts=now - 4000, estimate=1200.0)
    waiting = queue.add(subtask='waiting', status='queued', queued_ts=now - 725, estimate=2400.0)
    build = queue.add(subtask='build', verb='build', kind='build', lane=gui.jobqueue.TOOLS_LANE, place='tools-1',
                      command=['cargo', 'build'], admitted_ts=now - 30,
                      steps=[{'name': 'build', 'status': 'running'}, {'name': 'test', 'status': 'pending'}])
    done = queue.add(subtask='done', status='completed', exit_code=0, admitted_ts=now - 900, finished_ts=now - 300,
                     estimate=600.0)
    keys = [gui.job_key({'id': job}) for job in (build, counter, chain, overrun, waiting, done)]
    head = {
        chain: ['Agent: Dark39b   Task: r40   Sub-task: d3-route', 'Evaluates r40 on the d3 route.',
                'RUNNING regular 12m of ~40m'],
        counter: ['Agent: r40   Task: queue   Sub-task: counter', 'Checks the GUI lists the queue.',
                  'RUNNING express 2m of ~5m'],
        overrun: ['Agent: r40   Task: queue   Sub-task: overrun', 'Checks the GUI lists the queue.',
                  'RUNNING regular 1h06m of ~20m  OVERRUN'],
        waiting: ['Agent: r40   Task: queue   Sub-task: waiting', 'Checks the GUI lists the queue.',
                  'queued #1 ~40m waited 12m'],
        build: ['Agent: r40   Task: queue   Sub-task: build', 'Checks the GUI lists the queue.', 'RUNNING tools 30s'],
        done: ['Agent: r40   Task: queue   Sub-task: done', 'Checks the GUI lists the queue.',
               'completed exit 0 after 10m of ~10m']}
    foot = {chain: ['run chain  r40-queue  python -m triforce eval-chain --runs 250'],
            counter: ['run train  r40-queue  python scripts/train_round.py'],
            overrun: ['no progress reported · 1h06m of ~20m', 'run round  r40-queue  python scripts/train_round.py'],
            waiting: ['waits for a place in regular (1 of 2 running); spare is closed: one start a minute while the '
                      'load average sees the last: it started 30 seconds ago',
                      'run round  r40-queue  python scripts/train_round.py'],
            build: ['build  r40-queue  cargo build'],
            done: ['run round  r40-queue  python scripts/train_round.py']}
    counters = {chain: [('', 120, 250, 'runs', 0.48, '120 / 250 runs', '2 runs/s', '~1m left')],
                counter: [('', 1234, None, 'steps', None, '1234 steps', '45.2 steps/s', '2m of ~5m')]}
    steps = {build: [('build', 'running'), ('test', 'pending')]}
    colors = {chain: gui.C.accent, counter: gui.C.accent, overrun: gui.C.warn, waiting: gui.C.warn,
              build: gui.C.accent, done: gui.C.ok}
    assert gui.STATUS['running'][0] == gui.C.accent and gui.STATUS['queued'][0] == gui.C.warn
    (tmp_path / 'logs').mkdir()
    window = gui.Window(tmp_path / 'logs')
    try:
        assert window._shown() == keys and window._heading_at == 5
        views = {view.key: view for view in window.views}
        for job in head:
            card = views[gui.job_key({'id': job})].job_card
            assert texts(card.head.lines) == head[job] and texts(card.foot.lines) == foot[job], job
            assert card.head.lines[2][1] == colors[job] and card.head.lines[2][2].bold()   # the state: colour, bold
            assert [(bar.counter['label'], bar.counter['done'], bar.counter['total'], bar.counter['unit'],
                     bar.counter['fraction'], bar.counter['numbers'], bar.counter['speed'], bar.counter['time'])
                    for bar in card.bars] == counters.get(job, []), job
            assert all(bar.color == colors[job] for bar in card.bars)
            assert [(step['name'], step['status']) for step in card.steps.steps] == steps.get(job, [])
            assert card.steps.isHidden() is (job not in steps)
            assert not any('[' in text and '#' in text for text in card_lines(card))     # no text bar anywhere
            view = views[gui.job_key({'id': job})]
            assert view.model is None and view.header.isHidden() and not card.isHidden()
            card.grab()
        window.select(views[keys[2]], 'round')                          # a job without a folder: its card
        assert 'r40-d3-route' in window.detail.title.text()
        progress, = [rows for kind, title, rows in window.detail.summary.sections if title == 'Progress']
        assert progress == [('runs', 0.48, '120 / 250 runs · 2 runs/s · ~1m left', gui.C.accent)]
        job_rows = [rows for kind, title, rows in window.detail.summary.sections if title == 'Job'][0]
        assert [text for text, _ in job_rows][:3] == head[chain]
    finally:
        window.close()
        window.deleteLater()

    snapshot = gui.WebState(tmp_path / 'logs', clock=lambda: now, machine=lambda: '', scan_every=0).refresh()
    jobs = snapshot['jobs']
    assert [job['id'] for job in jobs] == keys and [job['ended'] for job in jobs] == [False] * 5 + [True]
    for web, job in zip(jobs, (build, counter, chain, overrun, waiting, done)):
        assert [web['headline'], web['description'], web['state']] == head[job] and web['color'] == colors[job].name()
        assert [text for text in (web['note'], web['command']) if text] == foot[job]
        assert [(c['label'], c['done'], c['total'], c['unit'], c['fraction'], c['numbers'], c['speed'], c['time'])
                for c in web['counters']] == counters.get(job, [])
        assert [(step['name'], step['status']) for step in web['steps']] == steps.get(job, [])
        assert web['folder'] == '' and web['plan'] is None and 'lines' not in web
    assert jobs[0]['steps'][0]['color'] == gui.C.accent.name() and jobs[0]['steps'][1]['label'] == 'pending'
    assert [job['place'] for job in jobs] == [None, None, None, None, 1, None]
    page = gui.web_page().decode()
    assert 'function jobHtml(job)' in page and '<div id="jobs">' in page and 'Finished &middot; last 60 min' in page
    assert 'function counterHtml(counter, color)' in page and 'function tallyHtml(tally)' in page


def test_a_waiting_jobs_card_says_what_holds_it_in_the_window_and_the_web_view(qapp, tmp_path, monkeypatch, queue):
    """Queue v2 (Dec 18): a waiting job's card says what holds it, its state line in short and its note in words: a
    training waiting for a training slot, a job waiting for its ``--after`` job, a job a free place is closed to by
    the load; one held by a slot or its ``--after`` job has no place in line (the jobs behind it may start first).
    The web view says the same."""
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    now = float(int(time_now()))
    (queue.directory / 'loadavg').write_text('52.00 50.00 48.00 3/900 4242\n', encoding='utf-8')
    first = queue.add(subtask='t1', kind='train', place='spare-1', admitted_ts=now - 600)
    second = queue.add(subtask='t2', kind='train', place='regular-1', admitted_ts=now - 600)
    queue.add(subtask='read', place='regular-2', admitted_ts=now - 600)
    slot = queue.add(subtask='slot', kind='train', status='queued', estimate=4 * 3600.0, queued_ts=now - 60)
    after = queue.add(subtask='after', status='queued', estimate=600.0, queued_ts=now - 50, after=[first])
    load = queue.add(subtask='load', status='queued', estimate=300.0, queued_ts=now - 40)
    jobs, queues, _ = gui.read_queue(now)
    assert queues['summary'].endswith(' · trainings 2/2 · full suites 0/1')
    live, _ = gui.queue_listing(jobs, now)
    places = {job['id']: place for job, place in live if job['status'] == 'queued'}
    assert places == {slot: None, load: 1, after: None}
    by_id = {job['id']: job for job in jobs}
    views = {job_id: gui.job_view(by_id[job_id], now, place) for job_id, place in places.items()}
    assert views[slot]['state'] == 'queued ~4h00m waited 1m  waits: training slot'
    assert views[slot]['note'] == f'waits for a training slot (2 of 2 trainings running: #{first}, #{second})'
    assert views[after]['state'] == f'queued express ~10m waited 50s  waits: after #{first}'
    assert views[after]['note'] == f'waits for #{first} (running) to end (--after)'
    assert views[load]['state'] == 'queued #1 express ~5m waited 40s  waits: load'
    assert views[load]['note'] == ('waits for a place in regular (2 of 2 running); express is closed: load 52.0 above '
                                   '45; spare is closed: load 52.0 above 15')
    (tmp_path / 'logs').mkdir()
    snapshot = gui.WebState(tmp_path / 'logs', clock=lambda: now, machine=lambda: '', scan_every=0).refresh()
    web = {job['id']: job for job in snapshot['jobs']}
    assert web[gui.job_key({'id': slot})]['state'].endswith('waits: training slot')
    assert web[gui.job_key({'id': after})]['note'] == f'waits for #{first} (running) to end (--after)'
    assert web[gui.job_key({'id': load})]['state'].startswith('queued #1 ')


def test_the_queues_by_name_head_the_window_and_the_web_view_and_say_when_the_file_is_ignored(qapp, tmp_path,
                                                                                               monkeypatch, queue):
    """The queues of the configuration in force by name, each with its places taken of its places and a closed one
    with why (the window's line over its list, the web view's over its jobs; ``read_queue``); a waiting job says
    what it waits for (``job_view``'s note); while the queues' file is ignored, why, in the warning colour."""
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    now = float(int(time_now()))
    queue.add(subtask='a', place='regular-1')
    queue.add(subtask='b', place='regular-2')
    queue.add(subtask='w', status='queued', estimate=3600.0)
    (queue.directory / 'loadavg').write_text('22.40 20.00 18.00 3/900 4242\n', encoding='utf-8')
    jobs, queues, _ = gui.read_queue(now)
    summary = ('express 0/1 · regular 2/2 · spare 0/1 closed but to trainings: load 22.4 above 15 · tools 0/2 · '
               'trainings 0/2 · full suites 0/1')
    assert queues == {'summary': summary, 'warning': ''}
    (waiting,) = [job for job in jobs if job['subtask'] == 'w']
    assert gui.job_view(waiting, now, 1)['note'] == ('waits for a place in regular (2 of 2 running); spare is closed: '
                                                     'load 22.4 above 15')
    path = gui.jobqueue.config_path(queue.directory)
    path.write_text('- name: regular\n  max-parallel: 9\n', encoding='utf-8')
    (tmp_path / 'logs').mkdir()
    window = gui.Window(tmp_path / 'logs')
    try:
        label = window.queues_label.text()
        assert not window.queues_label.isHidden() and 'QUEUES' in label and summary in label
        assert f'{path} is ignored (line 2: max-parallel 9 for queue regular' in label and gui.C.warn.name() in label
    finally:
        window.close()
        window.deleteLater()
    snapshot = gui.WebState(tmp_path / 'logs', clock=lambda: now, machine=lambda: '', scan_every=0).refresh()
    assert snapshot['queues']['summary'] == summary
    assert snapshot['queues']['warning'].startswith(f'{path} is ignored (line 2: max-parallel 9 for queue regular')
    assert snapshot['queues']['warning'].endswith('): the default stays in force')
    page = gui.web_page().decode()
    assert '<div id="queues"></div>' in page and 'queues.warning' in page


def test_a_job_with_a_plan_is_one_box_over_its_runs(qapp, tmp_path, monkeypatch, queue):
    """A job's tool records its log folder in its row once it writes its plan (``jobs.record_plan``): from then on
    the job's entry is ONE box (the owner, Nov 23: the job's card and the plan's header were two boxes "all over the
    place"; ``job_box``): the job's ``Agent / Task / Sub-task`` (not the plan's combined name) with the state, the
    plan's kind and its checkout as badges; the description; one line of facts saying nothing twice (the place and
    time against the estimate, OVERRUN in the warning colour, the plan's start, host and pid, nice; no elapsed time);
    the plan's overall bar for a plan of several runs; the command once; no bar of the queue row's counters that the
    plan's rows show (``runs``, ``steps``), but a bar for a counter with a name of its own while it goes (the 250
    test's ``bomb metrics``).  Under it the plan's rows as before; selecting it shows the plan in the detail pane.
    The web view the same box."""
    from triforce import events, jobs
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    logs, root = tmp_path / 'logs', tmp_path / 'gui-root'
    logs.mkdir()
    root.mkdir()
    job = queue.add(subtask='round', estimate=20.0, admitted_ts=time_now() - 60,
                    progress={'runs': {'done': 0, 'total': 2, 'unit': 'runs', 'rate': None, 'ts': time_now()}},
                    flags=[{'level': 'red', 'code': 'no-harvested', 'text': 'drew 0 harvested states'}])
    monkeypatch.setenv(jobs.JOB_ID_ENV, str(job))
    window = gui.Window(root)
    plan = None
    try:
        view, = window.views
        assert view.key == gui.job_key({'id': job}) and view.model is None and view.header.isHidden()
        assert not view.job_card.isHidden() and bars(view.job_card) == [('', 0, 2, 'runs', 0.0)]   # no plan yet
        plan = events.TrainingPlan(events.new_log_dir('r40-round', logs), 'r40-round', 'round',
                                   [{'specialist': 'ow-start'}, {'specialist': 'goriya'}])
        write_events(plan.directory / 'ow-start.jsonl', training_events(time_now() - 20, 4))
        plan.update_run(0, status='running')
        window._scan_and_update()
        assert window.views == [view] and view.model.dir.resolve() == plan.directory.resolve()
        assert len(view.rows) == 2 and view.model.statuses() == ['training', 'pending']
        box = one_box(view)
        assert box['headline'] == 'Agent: r40   Task: queue   Sub-task: round'
        assert 'r40-queue-round' not in str(box) and 'r40-round' not in box['headline']    # no combined name
        assert box['pills'][:2] == [('RUNNING', gui.C.warn), ('round', gui.C.muted)]       # overrun: warning colour
        assert box['pills'][2][1] == gui.C.faint and box['description'] == 'Checks the GUI lists the queue.'
        facts = fact_texts(box)
        assert facts[0] == 'regular · 1m of ~20s' and box['facts'][1] == ('OVERRUN', gui.C.warn)
        assert facts[2].startswith('started ') and any(' · pid ' in fact for fact in facts)
        assert any(fact.startswith('nice ') for fact in facts) and not any('elapsed' in fact for fact in facts)
        assert box['bar'] and box['command'] == 'run round  r40-queue  python scripts/train_round.py'
        assert box['flags'] == [('⚑ RED FLAG no-harvested — drew 0 harvested states', gui.C.bad)]   # jobs.flag
        assert view.header.height() == (gui.Header.BOX_TOP + gui.Header.BOX_ROW + 4 * gui.Header.BOX_LINE
                                        + gui.Header.BOX_BAR + gui.Header.BOX_BOTTOM)
        assert window.windowTitle().endswith('r40-round — Triforce training')
        window.select(view, 'round')                                   # the detail pane shows the plan
        assert 'r40-round' in window.detail.title.text() and window.detail.summary.sections
        for widget in (view.header, *view.rows):
            widget.grab()
        # A counter with a name of its own is a step of the job no row of the plan shows (the owner, Nov 24: the 250
        # test read RUNNING under its finished chain, its bomb metrics over the replays going on unseen): the box
        # draws it while it goes and is one counter's line taller; `runs`, named for its unit, is still not drawn.
        assert box['counters'] == []
        plain = view.header.height()
        going = {'runs': {'done': 2, 'total': 2, 'unit': 'runs', 'rate': 1.0, 'ts': time_now()},
                 'bomb metrics': {'done': 119, 'total': 250, 'unit': 'replays', 'rate': 0.5, 'ts': time_now()}}
        queue.update(job, progress=going)
        window._scan_and_update()
        box = one_box(view)
        assert [(c['label'], c['numbers'], c['time']) for c in box['counters']] == [
            ('bomb metrics', '119 / 250 replays', '~4m left')]
        assert view.header.height() == plain + gui.Header.BOX_COUNTER
        view.header.grab()
        done = {**view.job, 'progress': {**going, 'bomb metrics': {**going['bomb metrics'], 'done': 250}}}
        assert gui.job_box(done, view.model, time_now())['counters'] == []          # finished: gone again
    finally:
        window.close()
        window.deleteLater()
    try:
        snapshot = gui.WebState(root, machine=lambda: '', scan_every=0).refresh()
        web, = snapshot['jobs']
        assert Path(web['folder']).resolve() == plan.directory.resolve() and snapshot['plans'] == []
        assert web['plan']['plan'] == 'r40-round' and web['plan']['queued'] == ['goriya']
        assert web['box']['headline'] == box['headline'] and web['box']['bar']
        assert web['box']['pills'][:2] == [['RUNNING', gui.C.warn.name()], ['round', gui.C.muted.name()]]
        assert [text for text, _ in web['box']['facts']][:2] == ['regular · 1m of ~20s', 'OVERRUN']
        assert [(card['name'], card['plan']) for card in snapshot['cards']] == [('ow-start', 'r40-round')]
        assert web['box']['flags'] == [['⚑ RED FLAG no-harvested — drew 0 harvested states', gui.C.bad.name()]]
        assert web['flags'][0]['code'] == 'no-harvested' and web['flags'][0]['color'] == gui.C.bad.name()
        assert [c['numbers'] for c in web['box']['counters']] == ['119 / 250 replays']
        page = gui.web_page().decode()
        assert 'function boxHtml(job)' in page and "'</div>' + flagsHtml(job)" in page   # the box draws them
        assert 'box.counters.map(counter => counterHtml(counter, job.color))' in page
    finally:
        plan.finish('completed')
    # once it ended (its runs gone from the page) the web view still reads its plan for its box
    queue.update(job, status='completed', exit_code=0, finished_ts=time_now())
    queue.gone(job)
    web, = gui.WebState(root, machine=lambda: '', scan_every=0).refresh()['jobs']
    assert web['ended'] and web['box']['pills'][0] == ['COMPLETED', gui.C.ok.name()]
    assert [text for text, _ in web['box']['facts']][0].startswith('after ')


def speed_report(now):
    """A training's speed report (``jobs.speed``) as its tool writes it."""
    return {'steps': 50_000, 'total': 1_000_000, 'sps': 1010.0, 'mean': 957.0, 'rollout': 1020.0, 'games': 20,
            'network': 'hitnet-768', 'lookahead': '4:0.25', 'shape': 'hitnet-768, 20 games, look-ahead 4:0.25',
            'ts': now}


def test_a_running_trainings_speed_shows_under_its_counters_and_slow_in_the_warning_colour(qapp, tmp_path,
                                                                                           monkeypatch, queue):
    """A running training that reports its steps a second (``jobs.speed``, ``jobspeed``) shows
    ``jobspeed.speed_line`` as one line under its counters, on its card, in the detail pane, on its one box and in
    the web view; while its mark is SLOW also ``jobspeed.slow_line`` (the other jobs by id) in the warning colour, the
    card and the box that much taller; a job without a report, or one that ended, shows nothing new."""
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    now = float(int(time_now()))
    freeze_gui_clock(monkeypatch, now)
    progress = {'steps': {'done': 50_000, 'total': 1_000_000, 'unit': 'steps', 'rate': 957.0, 'ts': now}}
    ok_mark = {'state': 'ok', 'normal': '1,150 steps/s', 'normal_sps': 1150.0, 'rate': 1100.0}
    fast = queue.add(subtask='fast', kind='train', progress=progress, speed=speed_report(now), speed_mark=ok_mark)
    slow_mark = {'state': 'slow', 'normal': '1,460 steps/s', 'normal_sps': 1460.0, 'rate': 1010.0, 'below': 0.31,
                 'since': now - 840, 'others': [fast], 'load': 27.1, 'slow_rate': 1010.0, 'ts': now}
    slow = queue.add(subtask='slow', kind='train', progress=progress, speed=speed_report(now), speed_mark=slow_mark)
    plain = queue.add(subtask='plain', kind='train', progress=progress)
    ended = queue.add(subtask='ended', kind='train', status='completed', exit_code=0, finished_ts=now - 60,
                      speed=speed_report(now), speed_mark=ok_mark)
    fast_line = ('speed 957 steps/s mean (47.9 a game), last iteration 1,010, rollout 1,020, last 10 minutes 1,100 '
                 '[hitnet-768, 20 games, look-ahead 4:0.25]; normal 1,150 steps/s: ok')
    slow_line = ('speed 957 steps/s mean (47.9 a game), last iteration 1,010, rollout 1,020, last 10 minutes 1,010 '
                 '[hitnet-768, 20 games, look-ahead 4:0.25]; normal 1,460 steps/s: SLOW')
    slow_text = (f"SLOW: 31% below its normal (1,010 steps/s against 1,460) for 14 minutes since "
                 f"{gui.jobspeed.clock(now - 840)}, beside #{fast}; load 27.1")
    expected = {fast: [(fast_line, gui.C.muted)], slow: [(slow_line, gui.C.muted), (slow_text, gui.C.warn)],
                plain: [], ended: []}
    root = tmp_path / 'gui-root'
    root.mkdir()
    boxed, _ = checkout_job(queue, tmp_path / 'triforce-a', 'main', '261125_001_boxed')
    window = gui.Window(root)
    try:
        views = {view.key: view for view in window.views}
        cards = {job: views[gui.job_key({'id': job})].job_card for job in expected}
        for job, lines in expected.items():
            card = cards[job]
            assert [(text, color) for text, color, _ in card.speed.lines] == lines, job
            assert card.speed.isHidden() is (not lines)
            card.grab()
        # the speed is a line of the card's own: the card is that much taller, nothing overlaps
        line = gui.TextLines.line_height(gui.font(9))
        assert cards[fast].speed.minimumHeight() == line and cards[slow].speed.minimumHeight() == 2 * line
        assert cards[fast].height() == cards[plain].height() + line + gui.JobCard.SPACING
        assert cards[slow].height() == cards[fast].height() + line
        window.select(views[gui.job_key({'id': slow})], 'round')        # the detail pane: under its progress
        titles = [title for _, title, _ in window.detail.summary.sections]
        assert titles.index('Speed') == titles.index('Progress') + 1
        speed, = [rows for _, title, rows in window.detail.summary.sections if title == 'Speed']
        assert speed == expected[slow]
        window.select(views[gui.job_key({'id': plain})], 'round')
        assert 'Speed' not in [title for _, title, _ in window.detail.summary.sections]
        # a job with a plan: its one box draws the lines under its counters, a line's height each
        view = views[boxed]
        box = one_box(view)
        assert box['speed'] == []
        plain_height = view.header.height()
        queue.update(view.job['id'], speed=speed_report(now), speed_mark=slow_mark)
        window._scan_and_update()
        box = one_box(view)
        assert box['speed'] == expected[slow]
        assert view.header.height() == plain_height + 2 * gui.Header.BOX_LINE
        view.header.grab()
    finally:
        window.close()
        window.deleteLater()
    snapshot = gui.WebState(root, clock=lambda: now, machine=lambda: '', scan_every=0).refresh()
    web = {job['id']: job for job in snapshot['jobs']}
    for job, lines in expected.items():
        assert web[gui.job_key({'id': job})]['speed'] == [[text, color.name()] for text, color in lines]
    assert web[boxed]['box']['speed'] == [[text, color.name()] for text, color in expected[slow]]
    page = gui.web_page().decode()
    assert 'function speedHtml(lines)' in page and 'speedHtml(box.speed)' in page and 'speedHtml(job.speed)' in page


def test_frames_repaint_only_what_animates(qapp, tmp_path, monkeypatch):
    """The 30-a-second frame timer steps and repaints a folder only while something in it moves: a finished folder,
    once its bars have eased to their fill, costs nothing a frame (Nov 18: 153 finished folders repainted every
    frame took a whole core), and is repainted when its data changes; a running one is repainted every frame."""
    import json
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    now, me = time_now(), gui.process_started(os.getpid())
    done = web_plan(tmp_path, '261117_001_done', created=me, runs=[
        ({'specialist': 'zol', 'status': 'ok'}, training_events(now - 7200, 10, end=now - 600))])
    live = web_plan(tmp_path, '261117_002_live', created=me, runs=[
        ({'specialist': 'vire', 'status': 'running'}, training_events(now - 20, 4))])
    window = gui.Window(tmp_path)
    try:
        plan = json.loads((done / gui.PLAN_FILE).read_text())          # 'done' ends while shown: it stays, finished
        (done / gui.PLAN_FILE).write_text(json.dumps({**plan, 'status': 'completed', 'finished': iso(now - 600)}))
        window._scan_and_update()
        window.poll(force=True)
        assert window._shown() == [live, done]
        for view, animates in ((window.views[1], False), (window.views[0], True)):
            assert view.model.status() == ('running' if animates else 'completed')
            for _ in range(200):                                    # the bars ease to their fill
                window.frame()
            painted = []
            view.header.update = lambda painted=painted: painted.append('header')
            view.rows[0].update = lambda painted=painted: painted.append('row')
            for _ in range(30):
                window.frame()
            assert (painted.count('header'), painted.count('row')) == ((30, 30) if animates else (0, 0))
            if not animates:
                with open(done / 'zol.jsonl', 'a') as events:       # new data: the poll repaints it
                    events.write(json.dumps({'event': 'eval', 'ts': now, 'success_rate': 0.9}) + '\n')
                window.poll()
                assert 'header' in painted and 'row' in painted
                assert not view.header.settled and not view.rows[0].settled
    finally:
        window.close()
        window.deleteLater()


def test_a_waiting_jobs_right_click_moves_it_to_the_top_of_its_line(qapp, tmp_path, monkeypatch, queue):
    """The owner's right click (Nov 23): a waiting job's box offers "Move to the top of its line" (and, once moved,
    "Back to its own place"), which calls the queue's own move (``jobqueue.move_to_top``, as ``triforce job top``);
    the list re-sorts at once and the box shows the mark.  A running job offers nothing.  The web view shows the
    mark and no control."""
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    now = time_now()
    running = queue.add(subtask='running', admitted_ts=now - 60)
    first = queue.add(subtask='w1', status='queued', estimate=3600.0, queued_ts=now - 120)
    second = queue.add(subtask='w2', status='queued', estimate=3600.0, queued_ts=now - 60)
    older = queue.add(subtask='old', status='queued', estimate=3600.0, queued_ts=now - 30)
    keys = {job: gui.job_key({'id': job}) for job in (running, first, second, older)}
    (tmp_path / 'gui-root').mkdir()
    window = gui.Window(tmp_path / 'gui-root')
    try:
        assert window._shown() == [keys[running], keys[first], keys[second], keys[older]]
        views = {view.key: view for view in window.views}
        assert views[keys[running]].menu() is None                      # a running job keeps its place
        menu = views[keys[second]].menu()
        assert [(a.text(), a.isEnabled()) for a in menu.actions()] == [(gui.MOVE_UP, True)]
        menu.actions()[0].trigger()                                    # what the click on it does
        assert window._shown() == [keys[running], keys[second], keys[first], keys[older]]   # re-sorted at once
        views = {view.key: view for view in window.views}
        moved = views[keys[second]]
        assert moved.job['top_ts'] is not None and gui.jobqueue.MOVED_MARK in texts(moved.job_card.head.lines)[2]
        assert texts(moved.job_card.head.lines)[2].startswith('queued #1 ')
        assert [a.text() for a in moved.menu().actions()] == [gui.MOVE_UP, gui.MOVE_BACK]
        moved.job_card.grab()
        snapshot = gui.WebState(tmp_path / 'gui-root', machine=lambda: '', scan_every=0).refresh()
        web = {job['id']: job for job in snapshot['jobs']}
        assert gui.jobqueue.MOVED_MARK in web[keys[second]]['state']
        assert gui.jobqueue.MOVED_MARK not in web[keys[first]]['state']
        assert 'contextmenu' not in gui.web_page().decode()            # the web view stays read-only
        [a for a in moved.menu().actions() if a.text() == gui.MOVE_BACK][0].trigger()
        assert window._shown() == [keys[running], keys[first], keys[second], keys[older]]
    finally:
        window.close()
        window.deleteLater()


def test_a_job_that_ends_stays_under_finished_for_an_hour(qapp, tmp_path, monkeypatch, queue):
    """A job whose wrapper dies is marked dead when the GUI reads the queue and listed under 'finished' (process
    gone); a job stays there for ``RECENT_SECONDS`` (60 minutes) after it ended, then leaves by itself: the list never
    piles up."""
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    assert gui.RECENT_SECONDS == 3600
    live, dies = queue.add(subtask='live', admitted_ts=time_now() - 60), queue.add(subtask='dies',
                                                                                   admitted_ts=time_now() - 30)
    live_key, dies_key = gui.job_key({'id': live}), gui.job_key({'id': dies})
    (tmp_path / 'gui-root').mkdir()
    window = gui.Window(tmp_path / 'gui-root')
    try:
        assert window._shown() == [dies_key, live_key] and window._heading_at is None
        queue.gone(dies)
        window._scan_and_update()
        assert window._shown() == [live_key, dies_key] and window._heading_at == 1      # under 'finished'
        assert window.finished_heading.text() == 'FINISHED · LAST 60 MIN'
        state = window.views[1].job_card.head.lines[2]
        assert state[0].startswith('dead after ') and state[1] == gui.C.warn
        assert gui.STATUS['dead'] == (gui.C.warn, 'process gone')
        queue.update(dies, finished_ts=time_now() - gui.RECENT_SECONDS + 5)            # 59 minutes 55 seconds ago
        window._scan_and_update()
        assert window._shown() == [live_key, dies_key]
        queue.update(dies, finished_ts=time_now() - gui.RECENT_SECONDS - 10)           # past the hour
        window._scan_and_update()
        assert window._shown() == [live_key] and window.finished_heading.isHidden()
    finally:
        window.close()
        window.deleteLater()


# ------------------------------------------------------------------------------- every entry point of the job queue

# Every way a job runs through the queue (``triforce job``; the tools' entry points in ``triforce.jobs``), as the
# wrapper records it and as its tool writes its plan (``events.TrainingPlan``, ``logged_job``, ``progress_job``: the
# first plan recorded in the job's row by ``jobs.record_plan``): (entry point, the row's verb, its kind, the plan's
# kind; None: it writes no plan).  The owner watches the GUI to see what the machine is doing: a job missing from it
# is a broken GUI (Nov 22: two lab trainings ran, the GUI showed one queued batch).
ENTRY_POINTS = [
    ('triforce train', 'run', 'train', 'train'),
    ('triforce evaluate', 'run', 'eval', 'eval'),
    ('triforce evaluate --no-log', 'run', 'eval', None),
    ('triforce eval-chain', 'run', 'chain', 'chain'),
    ('triforce eval-chain --no-log', 'run', 'chain', None),
    ('triforce eval-batch', 'run', 'batch', 'eval-batch'),
    ('triforce select-checkpoint', 'run', 'batch', 'eval-batch'),
    ('scripts/train_round.py', 'run', 'round', 'round'),
    ('scripts/full_runs.py runs250', 'run', 'chain', 'chain'),  # its eval-chain writes the plan in --out
    ('triforce.lab.train', 'run', 'train', 'lab-train'),
    ('triforce.lab.bench', 'run', 'eval', 'eval'),
    ('triforce.lab.record', 'run', 'record', 'eval'),
    ('events.progress_job', 'run', 'eval', 'eval'),           # an experiment script's job (r36_merge_record.py)
    ('events.logged_job --no-log', 'run', 'eval', None),      # an experiment script without a folder
    ('a script', 'run', 'script', None),                      # anything else run as a job
    ('zelda-headless.py --golden', 'golden', 'golden', None),
    ('triforce job build', 'build', 'build', None),
    ('triforce job test', 'test', 'test', None),
]


@pytest.fixture
def job_env(tmp_path, monkeypatch):
    """A logs root for the jobs' folders and the window's own logs root, empty: whatever it shows it found through
    the queue."""
    logs, root = tmp_path / 'logs', tmp_path / 'gui-root'
    logs.mkdir()
    root.mkdir()
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    return logs, root


def run_as_job(queue, monkeypatch, **fields) -> int:
    """A running job of the queue whose tool is this process (``$TRIFORCE_JOB_ID``: its plans are recorded in the
    job's row); its id."""
    from triforce import jobs
    job = queue.add(**fields)
    monkeypatch.setenv(jobs.JOB_ID_ENV, str(job))
    return job


@pytest.mark.parametrize('entry,verb,kind,plan_kind', ENTRY_POINTS, ids=[entry for entry, *_ in ENTRY_POINTS])
def test_every_entry_point_is_listed_with_its_progress(qapp, queue, monkeypatch, job_env, entry, verb, kind,
                                                       plan_kind):
    """Whichever way a job runs, the Jobs list and the web view list it: a job without a plan by its card (who,
    its state, its verb, kind and command), one whose entry point writes a plan as one box (the same who, the state
    and the plan's kind as badges, the command) over its folder's runs."""
    import re
    from triforce import events
    logs, root = job_env
    subtask = re.sub('[^a-z0-9]+', '-', entry.lower()).strip('-')
    tools = verb in ('build', 'test')
    job = run_as_job(queue, monkeypatch, subtask=subtask, verb=verb, kind=kind, command=entry.split(),
                     lane=gui.jobqueue.TOOLS_LANE if tools else gui.jobqueue.JOBS_LANE,
                     place='tools-1' if tools else 'regular-1')
    plan = None
    if plan_kind is not None:
        plan = events.TrainingPlan(events.new_log_dir(subtask, logs), subtask, plan_kind,
                                   [{'specialist': 'a', 'status': 'running'}])
    try:
        window = gui.Window(root)
        try:
            view, = window.views
            headline = f'Agent: r40   Task: queue   Sub-task: {subtask}'
            command = f"{verb if verb == kind else f'{verb} {kind}'}  r40-queue  {entry}"
            assert view.key == gui.job_key({'id': job})
            assert (view.model is not None) is (plan is not None) and view.header.isHidden() is (plan is None)
            if plan is None:
                lines = card_lines(view.job_card)
                assert not view.job_card.isHidden() and lines[0] == headline and lines[-1] == command
                assert lines[2].startswith(f"RUNNING {'tools' if tools else 'regular'} ")
                view.job_card.grab()
            else:
                assert view.model.dir.resolve() == plan.directory.resolve() and len(view.rows) == 1
                assert view.model.plan['kind'] == plan_kind and view.model.status() == 'running'
                box = one_box(view)
                assert box['headline'] == headline and box['command'] == command and not box['bar']
                assert pill_texts(box)[:2] == ['RUNNING', plan_kind]
                assert fact_texts(box)[0].startswith(f"{'tools' if tools else 'regular'} · ")
                view.header.grab()
        finally:
            window.close()
            window.deleteLater()
        web, = gui.WebState(root, machine=lambda: '', scan_every=0).refresh()['jobs']
        assert web['id'] == gui.job_key({'id': job}) and web['headline'] == headline
        assert (web['plan'] is not None) is (plan is not None) and (web['box'] is not None) is (plan is not None)
    finally:
        if plan is not None:
            plan.finish('completed')


def test_a_lab_run_is_one_group_with_a_row_a_family(qapp, queue, monkeypatch, job_env):
    """A lab training (``triforce.lab.train``, as its ``RunLog`` writes it): one group, a row a family at the
    run's iteration of N, each with its own success and hearts, its share of the rows, the hits Link took an
    episode, the teacher term's weight and the auxiliary losses; the plan's time left is the families' (they train
    together), and the web view has a card a family."""
    from triforce import events
    from triforce.lab.train import KIND, RunLog
    logs, root = job_env
    run_as_job(queue, monkeypatch, subtask='lab-pair', kind='train', command=['python', '-m', 'triforce.lab.train'])
    keys = ['zol', 'zol@d3first']
    plan = events.TrainingPlan(events.new_log_dir('lab-pair', logs), 'lab-pair', KIND,
                               RunLog.runs(keys, 'r1', logs / 'run', 1000, 10))
    try:
        log = RunLog(plan, keys, 'r1')
        log.start(target_steps=1000, target_iterations=10, steps_per_update=100, start_iteration=0, start_steps=0)
        for iteration in (1, 2, 3):
            log.progress(iteration, 10, 100 * iteration, 1000, {
                'family/zol/success_rate': 0.5, 'family/zol/health_change': -0.2, 'family/zol/rows_share': 0.75,
                'family/zol/hits_taken_per_episode': 0.7, 'family/zol@d3first/success_rate': 0.9,
                'family/zol@d3first/health_change': -0.1, 'family/zol@d3first/rows_share': 0.25,
                'family/zol@d3first/hits_taken_per_episode': 0.3, 'losses/aux_hit': 0.12, 'losses/teacher_kl': 0.4,
                'success_rate': 0.6}, teacher=0.8)
        window = gui.Window(root)
        try:
            view, = window.views
            model, now = view.model, time_now()
            assert model.dir.resolve() == plan.directory.resolve() and model.plan['kind'] == gui.LAB_KIND
            assert [run.name for run in model.runs] == keys and model.statuses() == ['training', 'training']
            phases = [gui.row_phase(run, 'training', now) for run in model.runs]
            assert phases == ['training · it 3/10 · rows 75% · hits 0.70/ep · teacher 0.80 · aux hit 0.120',
                              'training · it 3/10 · rows 25% · hits 0.30/ep · teacher 0.80 · aux hit 0.120']
            badges = [gui.row_badge(run, 'training')[1] for run in model.runs]
            assert [parts[0][0] for parts in badges] == ['50%', '90%']                      # its own success
            assert [parts[1][0] for parts in badges] == ['-0.2♥', '-0.1♥']                  # its own hearts
            assert 0.3 <= model.fraction(now) <= 0.4          # iteration 3 of 10, moving toward the next update
            eta = model.eta(now)
            assert eta is not None and eta == max(run.eta(now) for run in model.runs)       # together, not summed
            assert gui.row_numbers(model.runs[0], 'training') == '300 / 1.0k'
            view.header.grab()
            for row in view.rows:
                row.grab()
        finally:
            window.close()
            window.deleteLater()
        snapshot = gui.WebState(root, machine=lambda: '', scan_every=0).refresh()
        assert [(card['name'], card['plan'], card['plan_kind']) for card in snapshot['cards']] == [
            (key, 'lab-pair', 'lab-train') for key in keys]
        assert 'rows 75%' in snapshot['cards'][0]['phase']
        log.end('completed', iterations=3, steps=300)
    finally:
        plan.finish('completed')


def test_a_scripts_job_shows_one_line_of_progress(qapp, queue, monkeypatch, job_env):
    """A script that runs as a job through ``events.progress_job`` has a folder and one row: done of the total in
    its unit, the success so far when it measures one; the same count is its job's progress bar."""
    from triforce import events
    logs, root = job_env
    run_as_job(queue, monkeypatch, subtask='merge-record', kind='script')
    with events.progress_job('r36-merge-record', 'eval', 4096, unit='decisions', root=logs) as progress:
        progress.update(1024, key='zol resets')
        window = gui.Window(root)
        try:
            view, = window.views
            run, = view.model.runs
            assert view.model.name == 'r36-merge-record' and view.model.status() == 'running'
            assert view.model.statuses() == ['evaluating'] and run.unit == 'decisions'
            box = one_box(view)
            assert pill_texts(box)[:2] == ['RUNNING', 'eval'] and not box['bar']
            assert gui.row_numbers(run, 'evaluating') == '1024 / 4096 decisions'
            assert gui.row_bar_label(run, 'evaluating', 0.25) == '1024/4096'
            assert gui.row_phase(run, 'evaluating', time_now()).startswith('1024/4096 decisions · ')
            assert gui.row_fraction(run, 'evaluating', time_now()) == 0.25
        finally:
            window.close()
            window.deleteLater()
    with events.progress_job('lab-bench', 'eval', 10, root=logs) as progress:
        progress.update(4, 0.75)
        model = gui.Training(progress.plan.directory)
        model.poll()
        run, = model.runs
        assert gui.row_rate(run, 'evaluating', time_now()).startswith('success 75%')
        assert gui.row_bar_label(run, 'evaluating', 0.4) == 'eval 4/10'
    model.poll()
    assert model.status() == 'completed' and model.statuses() == ['ok']


# ------------------------------------------------------------------- a job's progress, entry point by entry point
# What the owner watches (Nov 23): every job's progress drawn with widgets, never as a text bar; the 250-run test's
# runs so far (wins, deaths, stuck runs, the triforces taken, the furthest step), a chain's and a batch's the same
# way, a golden race's segments won and runs played, a training's steps, speed and success, a build's and a test's
# steps.

def chain_result(route_name: str, seed: int, steps: list, *, result: str = 'failure', reason: str = '',
                 last: str = ''):
    """A chain run (``runner.RunResult``) that played route ``steps`` in order, each room left by its exit but the
    last, which ended ``last`` (death, stuck) unless the run won."""
    from triforce import _native
    from triforce.runner import RoomRecord, RunResult
    route = _native.route_steps(route_name)
    rooms = [RoomRecord(index=index, level=route[step]['level'], room=f"0x{route[step]['room']:02x}",
                        in_cave=route[step]['in_cave'], specialist=route[step]['specialist'] or '', step=step,
                        outcome=last if last and index == len(steps) - 1 else 'exit-correct')
             for index, step in enumerate(steps)]
    return RunResult(route=route_name, seed=seed, result=result, reason=reason, rooms=rooms)


@pytest.fixture
def every_report(monkeypatch):
    """``jobs.progress`` writes every report (no two-second limit), its rates from this test's reports alone."""
    from triforce import jobs
    monkeypatch.setattr(jobs, 'PROGRESS_SECONDS', 0.0)
    monkeypatch.setattr(jobs, '_PROGRESS', {})


def section_titles(bar_list) -> list:
    return [title for _, title, _ in bar_list.sections]


def test_a_running_250_test_shows_its_runs_so_far(qapp, queue, monkeypatch, job_env, every_report):
    """``full_runs.py runs250`` as the queue runs it: its eval-chain child writes the plan in ``--out`` with the
    stream ``events.jsonl`` and reports its runs as the job's 'runs' counter.  The job and its plan are one box
    (the state, the kind, the time against the estimate and the time left; no counter bar); under it the chain
    card's widgets: the runs by how they ended (wins blue, stuck purple, deaths red, errors grey), how many took
    each dungeon's triforce in the route's order, the furthest route step reached and its room.  The web view the
    same."""
    from triforce import cli, events
    from triforce.runner import Route
    logs, root = job_env
    out = logs / 'runs250'
    run_as_job(queue, monkeypatch, subtask='runs250', kind='chain', place='express-1', estimate=330.0,
               command=['.venv/bin/python', 'scripts/full_runs.py', 'runs250', '--out', str(out)])
    stream = out / 'events.jsonl'
    runs = [chain_result('d3first', 0, list(range(16)), reason='died in (level 3, room 0x0f)', last='death'),
            chain_result('d3first', 1, list(range(61)), reason='died in (level 0, room 0x37)', last='death'),
            chain_result('d3first', 2, list(range(31)), reason='bounce-limit: 0:0x45', last='stuck'),
            chain_result('d3first', 3, [], result='error', reason='no model')]
    with events.logged_job('eval-chain-d3first-power-on', 'chain', [], directory=out, events=stream.name,
                           chain_runs=250):
        log = events.EventLog(stream)
        log.emit('chain_start', runs=250, parallel=10, route='d3first')
        progress = cli.chain_progress_events(log, 250, None, Route.load('d3first'), seconds=0.0)
        for result in runs:
            progress(result)
        window = gui.Window(root)
        try:
            view, = window.views
            now = time_now()
            assert view.model.plan['kind'] == 'chain' and view.model.dir.resolve() == out.resolve()
            assert not view.header.isHidden() and not view.chain_card.isHidden() and view.rows == []
            box = one_box(view)                 # the job and its chain plan: one box, no counter bar
            assert pill_texts(box)[:2] == ['RUNNING', 'chain'] and not box['bar']
            assert fact_texts(box)[0].startswith('express · ') and fact_texts(box)[-1].endswith(' left')
            assert view.model.fraction(now) == pytest.approx(4 / 250) and view.model.eta(now) is not None
            card = view.chain_card
            outcomes = card.outcomes.outcomes
            assert {key: outcomes[key] for key in ('total', 'done', 'wins', 'stucks', 'deaths', 'errors', 'other')} == {
                'total': 250, 'done': 4, 'wins': 0, 'stucks': 1, 'deaths': 2, 'errors': 1, 'other': 0}
            assert outcomes['label'] == '0 won the game · 2 died · 1 stuck · 1 error'
            assert gui.outcome_text(outcomes, with_runs=True) == '4/250 runs · ' + outcomes['label']   # its bar
            assert [color for count, color in gui.outcome_parts(outcomes) if count] == [
                gui.C.warn, gui.with_alpha(gui.C.bad, 210), gui.C.muted]
            assert [(item['level'], item['runs']) for item in card.tiles.triforces] == [
                (3, 2), (4, 1), (1, 0), (2, 0), (5, 0), (7, 0), (6, 0), (8, 0), (9, 0)]
            assert card.tiles.triforces[0]['share'] == 0.5 and card.tiles.triforces[0]['color'] == gui.rate_color(0.5)
            assert card.reach.furthest == {'step': 60, 'room': '0:0x37', 'steps': 275, 'fraction': 60 / 275,
                                           'label': 'step 60 of 275 · 0:0x37'}
            assert not card.tiles.isHidden() and not card.reach.isHidden()
            assert card.height() > gui.ChainCard.TOP + gui.ChainCard.TILES + gui.ChainCard.REACH
            _, timing = gui.chain_caption(view.model.chain(), now)
            assert is_runs_rate(timing[1]) and timing[2].endswith(' left')
            window.select(view, 'round')
            titles = ['Runs so far (4 of 250)', 'Triforces taken', 'Furthest']
            assert section_titles(window.detail.evaluation)[:3] == titles
            assert section_titles(window.detail.summary) == titles       # not a training's empty sections
            runs_so_far = window.detail.summary.sections[0][2]
            assert [(label, text) for label, _, text, _ in runs_so_far] == [
                ('won the game', '0/4'), ('stuck', '1/4'), ('died', '2/4'), ('errors', '1/4')]
            for widget in (view.header, card):
                widget.grab()
        finally:
            window.close()
            window.deleteLater()
        snapshot = gui.WebState(root, machine=lambda: '', scan_every=0).refresh()
        web, = snapshot['jobs']
        assert [(c['label'], c['done'], c['total'], c['unit']) for c in web['counters']] == [('', 4, 250, 'runs')]
        assert web['plan']['plan_kind'] == 'chain' and web['plan']['fraction'] == pytest.approx(4 / 250)
        chain_card, = snapshot['cards']
        assert chain_card['outcomes']['parts'] == [[1, gui.css_color(gui.C.warn)],
                                                   [2, gui.css_color(gui.with_alpha(gui.C.bad, 210))],
                                                   [1, gui.css_color(gui.C.muted)]]
        assert chain_card['tally']['triforces'][:2] == [['D3', 2, 0.5, gui.rate_color(0.5).name()],
                                                        ['D4', 1, 0.25, gui.rate_color(0.25).name()]]
        assert chain_card['tally']['furthest'] == {'fraction': 60 / 275, 'label': 'step 60 of 275 · 0:0x37'}
        assert is_runs_rate(chain_card['speed']) and chain_card['eta']
        # a win: every triforce, Dungeon 9's the game's end, the furthest step the end
        progress(chain_result('d3first', 4, list(range(275)), result='success'))
        model = gui.Training(out)
        model.poll()
        tally = gui.chain_tally(model.chain()['progress'])
        assert [item['runs'] for item in tally['triforces']] == [3, 2, 1, 1, 1, 1, 1, 1, 1]
        assert tally['furthest']['label'] == 'the end' and tally['furthest']['fraction'] == 1.0


def test_a_batch_chain_entry_shows_its_runs_so_far(qapp, queue, monkeypatch, job_env, every_report):
    """A batch's chain (``eval-batch``: each entry an eval-chain into its stream, its counter named for it) shows
    its runs so far the same way: the row's bar is the runs by how they ended, the detail tab the triforces and the
    furthest step; the job and its batch one box with the plan's bar (several entries)."""
    from triforce import cli, events, jobs
    from triforce.runner import Route
    logs, root = job_env
    run_as_job(queue, monkeypatch, subtask='r40-chains', kind='batch', command=['triforce', 'eval-batch', 'r40'])
    plan = events.TrainingPlan(events.new_log_dir('r40-chains', logs), 'r40-chains', 'eval-batch', [
        {'name': 'd3', 'kind': 'chain', 'events': 'd3.jsonl', 'total': 40, 'status': 'evaluating'},
        {'name': 'd4', 'kind': 'chain', 'events': 'd4.jsonl', 'total': 40, 'status': 'pending'}])
    try:
        jobs.progress(0, 2, 'entries', 'entries', force=True)
        log = events.EventLog(plan.directory / 'd3.jsonl')
        log.emit('chain_start', runs=40, parallel=10)
        progress = cli.chain_progress_events(log, 40, 'd3', Route.load('d3first', stop_step=24), seconds=0.0)
        for result in (chain_result('d3first', 0, list(range(24)), result='success'),
                       chain_result('d3first', 1, list(range(11)), reason='died in (level 3, room 0x4b)', last='death'),
                       chain_result('d3first', 2, list(range(21)), reason='wrong-exit-limit: 3:0x5c', last='stuck')):
            progress(result)
        window = gui.Window(root)
        try:
            view, = window.views
            box = one_box(view)                 # a batch of several entries: the plan's bar, its counts
            assert pill_texts(box)[:2] == ['RUNNING', 'eval-batch'] and box['bar']
            run = view.model.runs[0]
            assert view.model.statuses() == ['evaluating', 'pending']
            outcomes = gui.row_outcomes(run)
            assert (outcomes['done'], outcomes['wins'], outcomes['deaths'], outcomes['stucks'], outcomes['total']) == (
                3, 1, 1, 1, 40)
            # the row's bar: how its runs ended, short (its right column says '3 / 40 runs'; where the chain
            # starts is the detail pane's), cut at its end when the bar is too narrow
            assert outcomes['label'] == gui.outcome_text(outcomes) == '1 reached step 24 · 1 died · 1 stuck'
            assert outcomes['won'] == 'reached step 24 from step 0' and outcomes['runs'] == '3/40 runs'
            assert gui.row_numbers(run, 'evaluating') == '3 / 40 runs'
            narrow = gui.bar_label_text(outcomes['label'], 120)
            assert narrow.endswith('…') and outcomes['label'].startswith(narrow[:-1]) and len(narrow) > 4
            assert gui.bar_label_text(outcomes['label'], 1000) == outcomes['label']
            assert gui.row_outcomes(view.model.runs[1]) is None
            tally = gui.chain_tally(run.chain_progress)
            assert [(item['level'], item['runs']) for item in tally['triforces']] == [(3, 1)]
            assert tally['furthest']['label'] == 'step 23 of 275 · 3:0x3d'
            assert is_runs_rate(gui.run_speed(run, 'evaluating'))
            window.select(view, 0)
            assert section_titles(window.detail.evaluation)[:3] == ['Runs so far (3 of 40)', 'Triforces taken',
                                                                    'Furthest']
            for row in view.rows:
                row.grab()
        finally:
            window.close()
            window.deleteLater()
        snapshot = gui.WebState(root, machine=lambda: '', scan_every=0).refresh()
        card, = snapshot['cards']
        assert card['name'] == 'd3' and card['bar_label'] == '1 reached step 24 · 1 died · 1 stuck'
        assert card['outcomes']['parts'] == [[1, gui.css_color(gui.C.ok)], [1, gui.css_color(gui.C.warn)],
                                             [1, gui.css_color(gui.with_alpha(gui.C.bad, 210))]]
        assert card['tally']['triforces'] == [['D3', 1, 1 / 3, gui.rate_color(1 / 3).name()]]
    finally:
        plan.finish('completed')


def test_a_trainings_job_shows_its_steps_their_speed_and_its_success(qapp, queue, monkeypatch, job_env):
    """A training (``triforce train``): one box for the job and its plan (no bar: its one row says it all); its row
    the steps, steps a second and the success."""
    from triforce import events
    logs, root = job_env
    run_as_job(queue, monkeypatch, subtask='train-zol', kind='train', progress={
        'zol': {'done': 400, 'total': 1000, 'unit': 'steps', 'rate': 100.0, 'ts': time_now()}})
    plan = events.TrainingPlan(events.new_log_dir('train-zol', logs), 'train-zol', 'train',
                               [{'specialist': 'zol', 'status': 'running'}])
    try:
        write_events(plan.directory / 'zol.jsonl', training_events(time_now() - 4, 4))
        window = gui.Window(root)
        try:
            view, = window.views
            box = one_box(view)
            assert pill_texts(box)[:2] == ['RUNNING', 'train'] and not box['bar']
            run, = view.model.runs
            now = time_now()
            assert gui.row_numbers(run, 'training') == '400 / 1.0k'
            assert gui.row_rate(run, 'training', now).startswith('100 sps · ')
            assert gui.row_badge(run, 'training')[1][0] == ('36%', gui.rate_color(0.36))   # balanced success
            view.header.grab()
            view.rows[0].grab()
        finally:
            window.close()
            window.deleteLater()
        card, = gui.WebState(root, machine=lambda: '', scan_every=0).refresh()['cards']
        assert card['numbers'] == '400 / 1.0k' and card['speed'] == '100 sps'
        assert card['badge']['parts'][0][0] == '36%'
    finally:
        plan.finish('completed')


def test_a_golden_race_and_a_build_with_its_tests_show_their_counters_and_steps(qapp, queue, job_env):
    """Jobs without a plan are drawn from their row: a golden race's segments won of the route's (a bar) and its
    runs played (a number with its rate); a build with its test suites: each step with its state (the build
    completed, two suites running, one passed, one failed) and the Python suite's tests done of collected."""
    _, root = job_env
    now = time_now()
    golden = queue.add(subtask='golden', verb='golden', kind='golden', command=['zelda-headless.py', '--golden'],
                       estimate=600.0, progress={
                           'segments won': {'done': 3, 'total': 9, 'unit': 'segments', 'rate': 0.01, 'ts': now},
                           'runs played': {'done': 57, 'total': None, 'unit': 'runs', 'rate': 2.1, 'ts': now}})
    tests = queue.add(subtask='all+build', verb='test', kind='test', lane=gui.jobqueue.TOOLS_LANE, place='tools-1',
                      command=['maturin', 'develop'], admitted_ts=now - 30, steps=[
                          {'name': 'build', 'status': 'completed'}, {'name': 'test python', 'status': 'running'},
                          {'name': 'test asm', 'status': 'completed'}, {'name': 'asm check', 'status': 'running'},
                          {'name': 'test rust', 'status': 'failed'}],
                      progress={'tests': {'done': 120, 'total': 982, 'unit': 'tests', 'rate': 2.17, 'ts': now}})
    steps = [('build', 'completed'), ('test python', 'running'), ('test asm', 'completed'), ('asm check', 'running'),
             ('test rust', 'failed')]
    window = gui.Window(root)
    try:
        views = {view.key: view for view in window.views}
        race = views[gui.job_key({'id': golden})].job_card
        assert bars(race) == [('segments won', 3, 9, 'segments', 1 / 3), ('runs played', 57, None, 'runs', None)]
        assert [bar.counter['numbers'] for bar in race.bars] == ['3 / 9 segments', '57 runs']
        assert race.bars[1].counter['speed'] == '2.1 runs/s' and race.steps.isHidden()
        build = views[gui.job_key({'id': tests})].job_card
        assert [(step['name'], step['status']) for step in build.steps.steps] == steps and not build.steps.isHidden()
        assert bars(build) == [('', 120, 982, 'tests', 120 / 982)]
        assert texts(build.head.lines)[2].startswith('RUNNING tools ') and 'step' not in texts(build.head.lines)[2]
        window.select(views[gui.job_key({'id': tests})], 'round')
        step_rows, = [rows for _, title, rows in window.detail.summary.sections if title == 'Steps']
        assert step_rows == [(f"{name}: {gui.STATUS[status][1]}", gui.STATUS[status][0]) for name, status in steps]
        assert [gui.STATUS[status][0] for _, status in steps[:3]] == [gui.C.ok, gui.C.accent, gui.C.ok]
        assert gui.STATUS['failed'][0] == gui.C.bad
        race.grab()
        build.grab()
    finally:
        window.close()
        window.deleteLater()
    jobs = {job['id']: job for job in gui.WebState(root, machine=lambda: '', scan_every=0).refresh()['jobs']}
    assert [(c['label'], c['done'], c['total']) for c in jobs[gui.job_key({'id': golden})]['counters']] == [
        ('segments won', 3, 9), ('runs played', 57, None)]
    assert [(step['name'], step['status']) for step in jobs[gui.job_key({'id': tests})]['steps']] == steps


# --------------------------------------------------------------------------------- rates, each job's CPU and load

def test_every_rate_is_a_number_of_one_or_more():
    """The owner, Nov 25: "make all ratio above one [...] we might have 3.2 sec/test or 4.5 tests/sec, but never 0.23
    tests/sec" (``fmt_rate``, the one function for every rate the GUI prints a job's counter, a chain's runs, an
    evaluation's episodes): ``X unit/s`` from one a second, the time one takes below it (seconds, minutes past 90 s,
    hours past 90 minutes), the unit made singular (a final ``s`` off, a few by table, one already singular as it
    is); nothing for a rate of 0 or none."""
    assert gui.fmt_rate(1.0, 'tests') == '1 tests/s' and gui.fmt_rate(4.5, 'tests') == '4.5 tests/s'
    assert gui.fmt_rate(0.99, 'tests') == '1.0 s/test' and gui.fmt_rate(0.25, 'rust tests') == '4.0 s/rust test'
    assert gui.fmt_rate(0, 'tests') == '' and gui.fmt_rate(None, 'tests') == ''
    assert gui.fmt_rate(0.5, 'test') == '2.0 s/test' and gui.fmt_rate(0.5, 'ep') == '2.0 s/ep'
    assert gui.fmt_rate(1 / 150, 'chains') == '2.5 min/chain' and gui.fmt_rate(1 / 6000, 'chains') == '1.7 h/chain'
    assert gui.fmt_rate(1 / 89, 'runs') == '89.0 s/run' and gui.fmt_rate(1 / 91, 'runs') == '1.5 min/run'
    assert gui.fmt_rate(1234.5, 'steps') == '1,234 steps/s' and gui.fmt_rate(0.5, '') == '2.0 s each'
    assert [gui.singular(unit) for unit in ('runs', 'batches', 'processes', 'status', 'bomb metrics', 'ep')] == [
        'run', 'batch', 'process', 'status', 'bomb metric', 'ep']
    assert gui.fmt_episode_rate(3, 12) == '4.0 s/ep' and gui.fmt_episode_rate(30, 2) == '15 ep/s'
    assert gui.fmt_episode_rate(0, 5) == ''


def test_a_slow_counter_shows_the_time_one_takes_on_its_card(qapp, tmp_path, monkeypatch, queue):
    """A test suite's counter at a quarter of a test a second reads ``4.0 s/rust test`` on its card, in its detail
    pane's Progress row and in the web view, never ``0.25 rust tests/s``."""
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    now = time_now()
    job = queue.add(subtask='rust', verb='test', kind='test', lane=gui.jobqueue.TOOLS_LANE, place='tools-1',
                    progress={'rust tests': {'done': 10, 'total': 40, 'unit': 'rust tests', 'rate': 0.25, 'ts': now}})
    (tmp_path / 'logs').mkdir()
    window = gui.Window(tmp_path / 'logs')
    try:
        view, = window.views
        assert [bar.counter['speed'] for bar in view.job_card.bars] == ['4.0 s/rust test']
        window.select(view, 'round')
        progress, = [rows for _, title, rows in window.detail.summary.sections if title == 'Progress']
        assert '· 4.0 s/rust test ·' in progress[0][2]
        view.job_card.grab()
    finally:
        window.close()
        window.deleteLater()
    web, = gui.WebState(tmp_path / 'logs', machine=lambda: '', scan_every=0).refresh()['jobs']
    assert web['id'] == gui.job_key({'id': job}) and web['counters'][0]['speed'] == '4.0 s/rust test'


def test_each_running_jobs_cpu_and_load_sit_at_its_cards_top_right_and_give_way_first(qapp, tmp_path, monkeypatch,
                                                                                       queue):
    """The owner, Nov 25: "have each running task in the gui tell me how much cpu and load average it's taking up"
    and "Top right of card would be best. Though if the card shrinks too small I want the cpu and load average
    clipped, not anything else on the card currently".  A running job's card (and a job's box with a plan) shows
    ``CPU 13.4 cores (67%) · load 3.0 · waiting 38%`` at the right of its first line (``job_load``, from
    ``jobload.JobLoads``' samples of its unit's cgroup), with what the numbers are in its tooltip; a narrow card
    loses the waiting share first, then the load, then the CPU's share, then all of it, and every other line stays
    whole and the card no taller.  A queued job shows nothing; an ended one its CPU time and mean cores.  Over the
    list, beside the queues' line, the running jobs' sums beside the machine's and what is outside the queue
    (``loads_line``), in the warning colour when that lasts.  The web view the same."""
    from triforce import events, jobs
    from tests.test_jobload import Clock, FakeMachine
    monkeypatch.setattr(gui.MachineStatus, 'sample', lambda self: None)
    machine = FakeMachine(tmp_path / 'machine')
    ticks = gui.jobload.CLOCK_TICKS
    unit = machine.unit('tfjob-r45-busy-1.service', {4100: {4100: 'R', 4101: 'R', 4102: 'R', 4103: 'S'}},
                        pressure=38.4)
    box_unit = machine.unit('tfjob-r45-box-1.service', {4300: {4300: 'R'}})
    machine.machine(busy=0, idle=0)
    machine.loadavg(6.0)
    clock = Clock(100.0)
    loads = gui.jobload.JobLoads(proc=machine.proc, cgroup_root=machine.cgroups, clock=clock, threads=20,
                                 host='somewhere')
    now = time_now()
    busy = queue.add(subtask='busy', pid=4100, admitted_ts=now - 600)
    waiting = queue.add(subtask='waiting', status='queued', pid=4200)
    boxed = queue.add(subtask='box', pid=4300, admitted_ts=now - 30, place='regular-2')
    logs, root = tmp_path / 'logs', tmp_path / 'gui-root'
    logs.mkdir()
    root.mkdir()
    monkeypatch.setenv(jobs.JOB_ID_ENV, str(boxed))
    plan = events.TrainingPlan(events.new_log_dir('r45-box', logs), 'r45-box', 'round', [{'specialist': 'ow-start'}])
    full = 'CPU 13.4 cores (67%) · load 3.0 · waiting 38%'
    variants = [full, 'CPU 13.4 cores (67%) · load 3.0', 'CPU 13.4 cores (67%)', 'CPU 13.4 cores']
    window = gui.Window(root, loads)
    try:
        views = {view.key: view for view in window.views}
        card = views[gui.job_key({'id': busy})].job_card
        assert card.shown['load']['variants'] == ['load 3.0 · waiting 38%', 'load 3.0']     # one sample: no CPU yet
        header = views[gui.job_key({'id': boxed})].header
        plain_card, plain_header = card.height(), header.height()
        clock.now += 3.0
        machine.usage(unit, int(13.4 * 3e6))
        machine.usage(box_unit, int(0.5 * 3e6))
        machine.machine(busy=int(15.5 * 3 * ticks), idle=int(4.5 * 3 * ticks))
        window._sample_loads()
        card.refresh()
        assert card.shown['load'] == {'variants': variants, 'tip': gui.LOAD_TIP}
        assert card.head.aside == variants and card.toolTip() == gui.LOAD_TIP
        assert all(meaning in gui.LOAD_TIP for meaning in gui.LOAD_MEANINGS)
        head = ['Agent: r40   Task: queue   Sub-task: busy', 'Checks the GUI lists the queue.']
        assert texts(card.head.lines)[:2] == head and card.height() == plain_card    # no taller for it
        # Narrower and narrower: the waiting share goes first, then the load, the CPU's share, then all of it; the
        # headline is never cut for it.
        line_font, aside_font = card.head.lines[0][2], card.head.aside_font
        headline = gui.QFontMetrics(line_font).horizontalAdvance(head[0])
        for variant, expected in zip(variants + [''], variants + ['']):
            room = headline + gui.ASIDE_GAP + (gui.QFontMetrics(aside_font).horizontalAdvance(variant) if variant
                                               else 0) + 1
            assert card.head.aside_text(room) == expected
            assert card.head.aside_text(room - 2) != expected or not expected
        window.resize(1400, 900)
        window.show()
        splitter = window.jobs_splitter
        splitter.setSizes([int(headline) + 60, 1400 - int(headline) - 60])   # the list as narrow as a headline
        qapp.processEvents()
        assert card.head.width() < headline + gui.ASIDE_GAP + 40
        card.grab()
        assert card.head.aside_text() == '' and card.height() == plain_card
        assert texts(card.head.lines)[:2] == head and gui.QFontMetrics(line_font).elidedText(
            head[0], gui.Qt.TextElideMode.ElideRight, card.head.width()) == head[0]       # the headline whole
        splitter.setSizes([1000, 400])
        qapp.processEvents()
        card.grab()
        assert card.head.aside_text() == full and card.height() == plain_card
        queued = views[gui.job_key({'id': waiting})].job_card
        assert queued.shown['load'] is None and queued.head.aside == [] and queued.toolTip() == ''
        # The job with a plan: its one box, the load at the right of its first line, after its badges.
        window._scan_and_update()
        view = views[gui.job_key({'id': boxed})]
        box = one_box(view)
        assert box['load']['variants'][0] == 'CPU 0.5 cores (2%) · load 0.4'
        assert header.height() == plain_header and header.toolTip() == gui.LOAD_TIP
        header.resize(1400, header.height())
        header.grab()
        assert header.aside == box['load']['variants'][0]
        pill, bold = gui.QFontMetrics(gui.font(8.5, gui.QFont.Weight.Bold)), gui.font(12, gui.QFont.Weight.Bold)
        pills = 18 + gui.QFontMetrics(bold).horizontalAdvance(box['headline']) + 14 + sum(
            pill.horizontalAdvance(text) + 16 + 6 for text, _ in box['pills'])
        header.resize(int(pills) + 30, header.height())                 # every badge fits, the load does not
        header.grab()
        assert header.aside == '' and header.height() == plain_header
        # The line over the list: the jobs' sums, the machine's, what is outside the queue.
        line = gui.loads_line(loads.summary)
        assert line['jobs'] == 'jobs: 13.9 cores · load 3.4'
        assert line['machine'] == 'machine: 15.5 of 20 cores · load 6.0'
        assert line['outside'] == 'outside the queue: 1.6 cores · load 2.6' and not line['warn']
        label = window.loads_label.text()
        assert not window.loads_label.isHidden() and 'LOAD' in label and line['jobs'] in label
        assert line['outside'] in label and gui.C.warn.name() not in label
        snapshot = gui.WebState(root, machine=lambda: '', scan_every=0, loads=loads).refresh()
        web = {job['id']: job for job in snapshot['jobs']}
        assert web[gui.job_key({'id': busy})]['load'] == {'text': full, 'tip': gui.LOAD_TIP}
        assert web[gui.job_key({'id': waiting})]['load'] is None
        assert web[gui.job_key({'id': boxed})]['box'] and web[gui.job_key({'id': boxed})]['load']['text'] == (
            'CPU 0.5 cores (2%) · load 0.4')
        assert snapshot['loads'] == {**line, 'top': ''}
        page = gui.web_page().decode()
        assert 'function headHtml(job, left)' in page and '.jload{flex:0 100000 auto;min-width:0' in page
        assert 'overflow:hidden;white-space:nowrap;text-overflow:ellipsis' in page and '<div id="loads">' in page
        # It ends: its unit gone, its CPU time in all and its mean cores over its run.
        machine.vanish(unit, pids=[4100, 4101, 4102, 4103])
        clock.now += 3.0
        window._sample_loads()
        queue.update(busy, status='completed', exit_code=0, finished_ts=time_now())
        queue.gone(busy)
        window._scan_and_update()
        card = {view.key: view for view in window.views}[gui.job_key({'id': busy})].job_card
        assert card.shown['load']['variants'] == ['CPU time 40s · mean 0.1 cores', 'CPU time 40s']
    finally:
        window.close()
        window.deleteLater()
        plan.finish('completed')
    # Outside the queue for a minute and more: the warning colour, and the busiest process there named.
    summary = gui.jobload.Summary(jobs_cores=10.0, jobs_load=12.0, jobs=2, machine_cores=16.0, machine_load=20.0,
                                  threads=20, outside_cores=6.0, outside_load=8.0, outside_since=time_now() - 125,
                                  warn=True, top='pid 77 (5.8 cores): python stray.py')
    line = gui.loads_line(summary)
    assert line['warn'] and line['outside'] == ('outside the queue: 6.0 cores · load 8.0 for 2m · top pid 77 '
                                                '(5.8 cores): python stray.py')
    assert gui.C.warn.name() in gui.loads_html(line) and 'python stray.py' in gui.loads_tip(line)
    assert gui.loads_line(None) is None and gui.loads_html(None) == ''


def test_a_cards_counter_left_is_the_queues_time_left():
    """The queue's card and the run plan agree (docs/run-plan.md §3): ``job_counters``' 'left' is
    ``jobqueue.counter_left``, and the largest of them is ``jobqueue.time_left``."""
    now = 10_000.0
    job = {'status': 'running', 'admitted_ts': now - 60, 'estimate': 600.0,
           'progress': {'runs': {'done': 50, 'total': 250, 'rate': 2.0, 'unit': 'runs', 'ts': now},
                        'steps': {'done': 10, 'total': 40, 'rate': 0.1, 'unit': 'steps', 'ts': now}}}
    lefts = [counter['left'] for counter in gui.job_counters(job, now)]
    assert lefts == [100.0, 300.0]
    assert gui.jobqueue.time_left(job, now) == max(lefts)

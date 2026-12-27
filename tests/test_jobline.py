"""Which job starts next (``triforce.jobline``), without processes: every rule of docs/job-queue.md as a decision over
made-up jobs, load and graphics memory; the settings file; and a wrapper's turn against a database of the test's own
(a dead wrapper, one that doesn't answer, a reboot, a clock that jumps, no ``nvidia-smi``).  Two real wrappers racing
for the last slot are in ``test_job_queue.py``."""

import json
import os
import subprocess

import pytest

from triforce import gpu, jobline
from triforce import jobqueue as q
from triforce.jobline import Config, Machine, decide

NOW = 1_800_000_000.0
GB = 1024.0
CONFIG = Config()


def waiting(job_id: int, priority: int = 2, vram=None, estimate=600.0, **extra) -> dict:
    return {'id': job_id, 'status': 'queued', 'priority': priority, 'vram': None if vram is None else vram * GB,
            'estimate': estimate, 'queued_ts': NOW, 'verb': 'run', 'name': f'job{job_id}', 'kind': 'script', **extra}


def running(job_id: int, place: str, vram=None, held=None, ran=600.0, estimate=3600.0, **extra) -> dict:
    return {**waiting(job_id, vram=vram, estimate=estimate), 'status': 'running', 'place': place,
            'gpu_mb': None if held is None else held * GB, 'admitted_ts': NOW - ran, **extra}


def card(free: float) -> gpu.Card:
    return gpu.Card(NOW, 24 * GB, free * GB)


def start(jobs: list, load=5.0, free=22.0, last=None, config=CONFIG, **extra) -> tuple:
    found = decide(config, jobs, Machine(load, card(free), last), NOW, **extra)
    return found.start, found.place


def hold(job_id: int, jobs: list, load=5.0, free=22.0, last=None) -> tuple:
    return decide(CONFIG, jobs, Machine(load, card(free), last), NOW).holds[job_id]


REGULAR = [running(100 + index, f'regular-{index}') for index in range(1, 5)]
FAST = [running(200 + index, f'fast-{index}') for index in range(1, 3)]


# ------------------------------------------------------------------------------------------------ the line

def test_the_lowest_number_goes_first_and_within_a_number_the_one_that_joined_first():
    """Whatever their length, and whatever the clock said when they joined."""
    jobs = [waiting(1, 3), waiting(2, 2, estimate=9000), waiting(3, 2, estimate=5, queued_ts=NOW - 5000), waiting(4, 1),
            waiting(5, 65535), waiting(6, 0)]
    assert [job['id'] for job in jobline.line(jobs)] == [6, 4, 2, 3, 1, 5]
    assert start(jobs[:3]) == (2, 'regular-1')


def test_a_job_behind_another_is_passed_until_that_one_ends_and_keeps_its_place():
    behind, other = waiting(1, after=[9]), waiting(2)
    assert start([behind, other]) == (2, 'regular-1')
    assert [(job['id'], place) for job, place in jobline.numbered([behind, other])] == [(1, None), (2, 1)]
    assert start([{**behind, 'ready_ts': NOW}, other]) == (1, 'regular-1')


# ------------------------------------------------------------------------------------------------ the slots

@pytest.mark.parametrize('taken, load, place', [
    (0, 500, 'regular-1'), (1, 49.9, 'regular-2'), (1, 50, None), (2, 44.9, 'regular-3'), (2, 45, None),
    (3, 34.9, 'regular-4'), (3, 35, None), (4, 0, None), (0, None, 'regular-1'), (1, None, None)])
def test_each_regular_slot_opens_under_its_load(taken, load, place):
    assert start([*REGULAR[:taken], waiting(1)], load)[1] == place


def test_a_slot_that_is_free_again_is_taken_by_its_own_line():
    """Slot 1 is open at any load, whichever others are still running."""
    assert start([*REGULAR[1:], waiting(1)], 60) == (1, 'regular-1')
    assert start([REGULAR[0], *REGULAR[2:], waiting(1)], 60)[0] is None


@pytest.mark.parametrize('busy, load, place', [
    ([], 500, 'fast-1'), (FAST[:1], 44.9, 'fast-2'), (FAST[:1], 45, 'regular-1'), (FAST, 5, 'regular-1'),
    ([*FAST[:1], REGULAR[0]], 46, 'regular-2'), ([*FAST[:1], REGULAR[0]], 50, None), ([*FAST, *REGULAR], 5, None)])
def test_a_1_takes_any_slot_that_is_open_the_fast_ones_first(busy, load, place):
    assert start([*busy, waiting(1, 1)], load)[1] == place


def test_a_2_never_takes_a_fast_slot():
    assert start([*REGULAR, waiting(1, 2)]) == (None, None)


def test_a_0_needs_no_slot_until_the_load_is_over_75():
    full = [*FAST, *REGULAR]
    assert start([*full, waiting(1, 0)], 75) == (1, jobline.NO_SLOT)
    assert start([*full, waiting(1, 0)], 75.1) == (None, None)
    assert start([waiting(1, 0)], 90) == (1, 'fast-1')              # a slot that is open at any load
    beside = running(300, jobline.NO_SLOT)
    assert start([*full, beside, waiting(1, 0)], 60) == (1, jobline.NO_SLOT)        # as many as needed
    assert start([*full[:-1], beside, waiting(1, 2)], 5) == (1, 'regular-4')        # and they take no slot


def test_one_start_every_20_seconds_which_a_0_does_not_wait_for():
    assert start([waiting(1, 1)], last=NOW - 19)[0] is None
    assert start([waiting(1, 1)], last=NOW - 20)[0] == 1
    assert start([waiting(1, 1), waiting(2, 0)], last=NOW)[0] == 2
    assert start([waiting(1, 1)], last=NOW + 500)[0] == 1               # the clock went back since
    assert hold(1, [waiting(1)], last=NOW - 5) == (
        'start', 'starts next: one start every 20 seconds, the last was 5 seconds ago')


def test_the_first_job_that_fits_starts_and_only_one_of_them():
    found = decide(CONFIG, [waiting(1, vram=18.5), waiting(2), waiting(3), running(9, 'regular-1', 6, 6)],
                   Machine(5.0, card(16)), NOW)
    assert (found.start, set(found.holds)) == (2, {1, 3})


# ------------------------------------------------------------------------------------------------ graphics memory

def test_all_jobs_together_stay_within_the_budget():
    beside = [running(9, 'regular-1', 9.0, 9.0), running(8, 'regular-2', 4.0, 4.0)]
    assert start([*beside, waiting(1, vram=6.0)], free=24)[0] == 1                 # 19 exactly
    assert start([*beside, waiting(1, vram=6.1)], free=24)[0] is None
    assert start([*beside, waiting(1)])[0] == 1                                    # no card, no question


def test_what_is_really_free_counts_less_what_our_jobs_have_asked_for_and_not_taken():
    """The player, another project, a job that never asked: all on the card. A job that has just started holds little
    yet and will hold what it asked for."""
    grown, new = running(9, 'regular-1', 6.0, 6.0), running(9, 'regular-1', 6.0, 0.5)
    assert start([grown, waiting(1, vram=5.0)], free=5.0)[0] == 1
    assert start([grown, waiting(1, vram=5.0)], free=4.9)[0] is None
    assert start([new, waiting(1, vram=5.0)], free=10.5)[0] == 1
    assert start([new, waiting(1, vram=5.0)], free=10.4)[0] is None


def test_a_job_that_asked_for_nothing_counts_for_what_it_holds():
    """One of the old queue too, by its training's own report."""
    for job in (running(9, 'regular-1', None, 14.0), running(9, 'regular-1', speed={'gpu_mb': 14.0 * GB})):
        assert start([job, waiting(1, vram=5.0)])[0] == 1
        assert start([job, waiting(1, vram=5.1)])[0] is None
    assert start([running(9, 'regular-1', 4.0, 15.0), waiting(1, vram=5.0)])[0] is None     # it took more than it asked


def test_a_card_that_cant_be_read_leaves_the_budget_alone():
    blind = Machine(5.0, gpu.Card(NOW))
    beside = running(9, 'regular-1', 12.0)
    assert decide(CONFIG, [beside, waiting(1, vram=7.0)], blind, NOW).start == 1
    assert decide(CONFIG, [beside, waiting(1, vram=7.1)], blind, NOW).start is None


def test_the_card_is_asked_before_a_start_that_needs_it_and_only_then():
    unread = Machine(5.0)
    found = decide(CONFIG, [waiting(1, vram=5.0), waiting(2)], unread, NOW)
    assert (found.start, found.ask) == (None, 1)
    assert decide(CONFIG, [waiting(1), waiting(2, vram=5.0)], unread, NOW).ask is None       # another starts first
    assert decide(CONFIG, [running(9, 'regular-1', 18.0), waiting(1, vram=5.0)], unread, NOW).ask is None


def test_a_job_that_needs_more_than_there_is_holds_nobody():
    jobs = [waiting(1, vram=19.5), waiting(2, vram=5.0, estimate=9e5)]
    assert start(jobs)[0] == 2
    assert 'can never start' in hold(1, jobs)[1]


# ---------------------------------------------------------------------------------------- a job too big for the rest

BIG = waiting(1, vram=12.0)
HOLDER = running(9, 'regular-1', 10.0, 10.0, ran=600, estimate=4200)        # an hour left


def test_a_job_behind_a_big_one_starts_only_if_it_ends_before_the_big_one_could_start():
    assert start([HOLDER, BIG, waiting(2, vram=3.0, estimate=3600)])[0] == 2
    assert start([HOLDER, BIG, waiting(2, vram=3.0, estimate=3601)])[0] is None
    assert start([HOLDER, BIG, waiting(2, vram=9.5, estimate=60)])[0] is None               # doesn't fit now
    assert start([HOLDER, BIG, waiting(2, vram=3.0, estimate=None, timeout=3000)])[0] == 2
    assert start([HOLDER, BIG, waiting(2, vram=3.0, estimate=None)])[0] is None             # nobody knows how long
    assert start([HOLDER, BIG, waiting(2, vram=3.0, estimate=9000), waiting(3, vram=3.0, estimate=60)])[0] == 3
    assert hold(1, [HOLDER, BIG])[1] == ('waits for graphics memory: it needs 12.0 GB, 9.0 GB of our 19.0 GB are left; '
                                         'room in about 1 hour, when #9 ends')
    assert hold(2, [HOLDER, BIG, waiting(2, vram=3.0, estimate=9000)])[1].startswith('waits behind #1')


def test_a_job_that_uses_no_card_and_a_lower_number_always_pass():
    assert start([HOLDER, BIG, waiting(2, estimate=9e5)])[0] == 2
    assert start([HOLDER, BIG, waiting(2, 1, vram=3.0, estimate=9e5)])[0] == 2


def test_when_the_big_one_could_start_goes_by_progress_then_estimate_then_timeout():
    small = waiting(2, vram=3.0, estimate=1000)
    by_progress = {**HOLDER, 'progress': {'steps': {'done': 10, 'total': 100, 'rate': 0.1}}}        # 900 s left
    assert start([by_progress, BIG, small])[0] is None
    assert start([{**HOLDER, 'estimate': None, 'timeout': 1700.0}, BIG, small])[0] == 2             # 1100 s left
    assert start([{**HOLDER, 'timeout': 1500.0}, BIG, small])[0] is None                            # stopped in 900 s
    assert start([{**HOLDER, 'estimate': 500.0}, BIG, small])[0] is None                            # any moment now


def test_the_big_one_waits_for_as_many_ends_as_it_needs():
    first, second = running(8, 'regular-2', 4.0, 4.0, ran=0, estimate=500), {**HOLDER, 'vram': 9 * GB, 'gpu_mb': 9 * GB}
    big = waiting(1, vram=11.0)                         # 6 GB left, 10 after the first, 19 after the second in an hour
    assert start([first, second, big, waiting(2, vram=3.0, estimate=3000)])[0] == 2


def test_while_other_programs_hold_the_card_those_that_fit_go_ahead():
    """Our jobs' ends would not make the room: nobody knows when there is any."""
    jobs = [running(9, 'regular-1', 2.0, 2.0), waiting(1, vram=12.0), waiting(2, vram=3.0, estimate=9e5)]
    assert start(jobs, free=8.0)[0] == 2
    assert 'nobody knows' in hold(1, jobs, free=8.0)[1] and 'other programs' in hold(1, jobs, free=8.0)[1]
    # ... but with our job's end the room is there: then it is kept.
    assert start([running(9, 'regular-1', 6.0, 6.0), *jobs[1:]], free=8.0)[0] is None


# ------------------------------------------------------------------------------------------------ the numbers

def test_a_run_of_priority_1_is_stopped_and_a_build_keeps_its_own_time():
    def stops(**fields):
        return jobline.stop_after(CONFIG, {'priority': 1, 'verb': 'run', 'timeout': None, **fields})
    assert (stops(), stops(timeout=600), stops(timeout=9000), stops(verb='golden')) == (1800, 600, 1800, 1800)
    assert (stops(verb='test'), stops(verb='build', timeout=9000), stops(priority=2)) == (None, 9000, None)


# ------------------------------------------------------------------------------------------------ the settings

def test_the_default_file_says_what_is_in_force_without_it():
    assert jobline.parse_config(jobline.DEFAULT_TEXT) == Config()
    assert (CONFIG.regular, CONFIG.fast, CONFIG.memory) == ((None, 50, 45, 35), (None, 45), 19 * GB)
    assert [CONFIG.share(priority) for priority in (0, 1, 2, 3, 65535)] == [100, 100, 100, 10, 10]


def test_each_setting_is_read_and_a_missing_one_keeps_its_default():
    text = ('regular-slots: [always, 12.5]   # two\nfast-slots: [always]\nurgent-load: 30\nstart-every: 0\n'
            'graphics-memory: 12.5GB\nshort-job: 1h30m\ncpu-share: [90, 3, 2, 1]\n')
    assert jobline.parse_config(text) == Config((None, 12.5), (None,), 30.0, 0.0, 12.5 * GB, 5400.0, (90, 3, 2, 1))
    assert jobline.parse_config('') == Config()


@pytest.mark.parametrize('text, says', [
    ('regular-slots: [50, 35]', 'line 1: regular-slots: [50, 35]: a list of 1 to 16 load averages, the first `always`'),
    ('regular-slots: []', 'the first `always`'), ('fast-slots: always', 'the first `always`'),
    ('\nregular-slots: [always, fifty]', 'line 2: regular-slots'), ('graphics-memory: 19', 'an amount with its unit'),
    ('graphics-memory: 0G', 'an amount'), ('start-every: 60', 'with its unit'), ('short-job: 30', 'with its unit'),
    ('cpu-share: [50, 30, 10]', 'four whole numbers'), ('cpu-share: [50, 30, 10, 0]', 'four whole numbers'),
    ('urgent-load: high', 'a load average'), ('urgent-load:', 'nothing'),
    ('urgent-load: 75\nurgent-load: 80', 'line 2: urgent-load is there twice'),
    ('max-trainings: 2', "line 1: 'max-trainings: 2' is not one of the settings (regular-slots, "),
    ('- name: express', 'is not one of the settings')])
def test_a_mistake_is_refused_with_its_line_and_what_is_allowed(text, says):
    with pytest.raises(jobline.ConfigError) as refused:
        jobline.parse_config(text)
    assert says in str(refused.value)


# ------------------------------------------------------------------------------------------------ a wrapper's turn

class Line:
    """A queue folder with rows and the locks of their wrappers."""

    def __init__(self, folder):
        self.folder, self.con, self.locks = folder, q.connect(folder), {}

    def add(self, **fields) -> int:
        fields = {'status': 'queued', 'priority': 2, 'verb': 'run', 'agent': 'A', 'queued_ts': NOW, 'estimate': 600.0,
                  **fields}
        job_id = self.con.execute(f"INSERT INTO jobs ({', '.join(fields)}) VALUES ({', '.join('?' * len(fields))})",
                                  tuple(fields.values())).lastrowid
        self.locks[job_id] = q.take_lock(q.lock_path(self.folder, f'job-{job_id}'))
        return job_id

    def die(self, job_id: int):
        os.close(self.locks.pop(job_id))

    def row(self, job_id: int) -> dict:
        return q.read_jobs(self.con, 'id = ?', (job_id,))[0]

    def turn(self, job_id: int, now: float = NOW) -> jobline.Turn:
        with q.transaction(self.con):
            return jobline.turn(self.con, self.folder, job_id, now)

    def close(self):
        for lock in self.locks.values():
            os.close(lock)
        self.con.close()


@pytest.fixture
def queue(tmp_path, monkeypatch):
    load = tmp_path / 'loadavg'
    load.write_text('5.0 1 1 2/900 4242\n')
    monkeypatch.setenv(jobline.LOADAVG_ENV, str(load))
    line = Line(tmp_path / 'queue')
    yield line
    line.close()


def test_a_wrapper_that_was_killed_frees_its_place_and_its_memory_at_the_next_look(queue):
    held = queue.add(status='running', place='regular-1', admitted_ts=NOW - 100, vram=15 * GB)
    mine = queue.add(vram=6 * GB)
    with q.transaction(queue.con):
        jobline.keep_card(queue.con, gpu.Card(NOW, 24 * GB, 20 * GB))
    assert queue.turn(mine).hold == 'memory'
    queue.die(held)
    assert queue.turn(mine).place == 'regular-1' and queue.row(held)['status'] == 'dead'


def test_after_a_reboot_every_job_of_before_is_dead_and_the_next_one_starts(queue):
    before = [queue.add(status='running', place='regular-1', admitted_ts=NOW - 100), queue.add(), queue.add(priority=0)]
    for job_id in before:
        queue.die(job_id)
    mine = queue.add(queued_ts=NOW + 500)
    assert queue.turn(mine, NOW + 500).place == 'regular-1'
    assert [queue.row(job_id)['status'] for job_id in before] == ['dead'] * 3


def test_a_wrapper_that_doesnt_answer_is_passed_and_gets_its_turn_again(queue):
    """Suspended at a terminal, say: its lock is held and it never starts its job."""
    stuck, mine = queue.add(), queue.add()
    assert queue.turn(mine).place is None and queue.turn(mine).hold == 'start'
    assert queue.turn(mine, NOW + jobline.OFFER_SECONDS).place is None
    assert queue.turn(mine, NOW + jobline.OFFER_SECONDS + 1).place == 'regular-1'
    assert queue.turn(stuck, NOW + jobline.OFFER_SECONDS + 2).place == 'regular-1'


def test_a_wrapper_whose_turn_comes_and_goes_is_not_taken_for_stuck(queue, tmp_path):
    """The load rose and fell again: its half minute starts anew."""
    queue.add(status='running', place='regular-1', admitted_ts=NOW - 900)
    queue.add()
    mine = queue.add()
    load = tmp_path / 'loadavg'
    assert queue.turn(mine).place is None
    load.write_text('90 1 1 1/1 1\n')
    assert queue.turn(mine, NOW + 20).hold == 'load'
    load.write_text('5 1 1 1/1 1\n')
    assert queue.turn(mine, NOW + 40).place is None


def test_a_clock_that_jumps_holds_nobody(queue):
    """A start, an offer and a card reading of a time still to come are no reason to wait."""
    queue.add(status='completed', admitted_ts=NOW + 9000, finished_ts=NOW + 9001)
    other, mine = queue.add(queued_ts=NOW + 9000, vram=5 * GB), queue.add()
    with q.transaction(queue.con):
        jobline.keep_card(queue.con, gpu.Card(NOW + 9000, 24 * GB, 0.0))
    assert queue.turn(other, NOW + 9002).hold == 'memory'                # before the clock went back
    assert queue.turn(other).ask                                        # the reading isn't taken for today's
    with q.transaction(queue.con):
        jobline.keep_card(queue.con, gpu.Card(NOW, 24 * GB, 20 * GB))
    assert queue.turn(other).place == 'regular-1' and queue.turn(mine).hold == 'start'


def test_after_ok_skips_a_job_whose_job_failed_and_after_runs_it(queue):
    first = queue.add(status='running', place='regular-1', admitted_ts=NOW - 100)
    any_end, only_ok = (queue.add(after=json.dumps([first]), after_ok=ok) for ok in (0, 1))
    assert queue.turn(any_end).waits == f'waits for #{first} ? (running) to end (--after)'
    q.update(queue.con, first, status='failed', exit_code=1, finished_ts=NOW + 10)
    queue.die(first)
    assert queue.turn(only_ok, NOW + 200).skip == (f'not run: #{first} failed (exit 1), and --after-ok asks each to '
                                                   f'complete')
    assert queue.turn(any_end, NOW + 200).place == 'regular-1'
    assert queue.row(any_end)['ready_ts'] == NOW + 10


def test_a_broken_settings_file_keeps_the_last_good_one_for_every_wrapper(queue):
    path = jobline.config_path(queue.folder)
    path.write_text('regular-slots: [always]\n')
    queue.add(status='running', place='regular-1', admitted_ts=NOW - 900)
    mine = queue.add()
    assert queue.turn(mine).hold == 'slot'
    path.write_text('regular-slots: [always, many]\n')
    held = queue.turn(mine)
    assert held.hold == 'slot' and f'{path} is ignored (line 1: regular-slots' in held.reason(queue.row(mine))
    path.write_text('regular-slots: [always, 50]\n')                 # read again at the next look
    assert queue.turn(mine).place == 'regular-2'
    path.write_text('no-such-setting: 1\n')
    q.set_setting(queue.con, 'queue', 'a-later-setting: 2\n', NOW)      # kept by code that knows it
    assert queue.turn(mine).config.source == 'default'


def test_another_number_for_a_waiting_job_by_its_agent_the_lead_or_the_owner(queue):
    mine, long, gone = queue.add(agent='Fresh40'), queue.add(agent='Fresh40', estimate=7200.0), queue.add()
    q.update(queue.con, gone, status='running')

    def give(job_id: int, priority: int, agent: str) -> int:
        return jobline.set_priority(queue.con, queue.folder, job_id, priority, agent)['priority']
    assert (give(mine, 3, 'Fresh40'), give(mine, 1, 'lead'), give(mine, 0, 'owner')) == (3, 1, 0)
    assert queue.row(mine)['priority'] == 0
    assert [flag['text'] for flag in queue.row(mine)['flags']] == ['priority 3 to 1 by lead',
                                                                   'priority 1 to 0 by owner']
    for job_id, priority, agent, why in ((mine, 0, 'Fresh40', 'for the lead and the owner alone'),
                                         (mine, 3, 'Other', "Fresh40's: Other changes only its own"),
                                         (long, 1, 'Fresh40', 'jobs of 30 minutes at most'),
                                         (gone, 1, 'lead', 'is running, not waiting'),
                                         (999, 1, 'lead', 'not in the queue')):
        with pytest.raises(jobline.PriorityError, match=why):
            give(job_id, priority, agent)


def test_a_waiting_row_without_a_number_is_shown_and_never_starts(queue):
    """An old wrapper's, left over from before the one line: it takes no turn, no place in the line, no number."""
    queue.con.execute('DROP TRIGGER jobs_join')
    old, mine = queue.add(priority=None, name='old'), queue.add()
    assert queue.turn(mine).place == 'regular-1'
    with q.transaction(queue.con):
        state = jobline.survey(queue.con, queue.folder, NOW)
    assert [(job['id'], place) for job, place in jobline.numbered(state.jobs)] == [(mine, 1), (old, None)]
    assert 'never starts' in state.jobs[0]['waits'] and state.first().startswith(f'next: #{mine}')
    with pytest.raises(jobline.PriorityError, match='never starts'):
        jobline.set_priority(queue.con, queue.folder, old, 1, 'lead')


def test_the_survey_says_how_full_the_machine_is_and_why_the_first_waits(queue):
    queue.add(status='running', place='regular-1', admitted_ts=NOW - 600, vram=10 * GB, gpu_mb=9 * GB, estimate=4200.0)
    queue.add(status='running', place='fast-1', priority=1, admitted_ts=NOW - 600)
    behind = queue.add(after='[1]')
    big = queue.add(vram=12 * GB, name='big', kind='train')
    with q.transaction(queue.con):
        jobline.keep_card(queue.con, gpu.Card(NOW - 10, 24 * GB, 13 * GB))
        state = jobline.survey(queue.con, queue.folder, NOW)
    assert state.summary() == ('regular slots 1 of 4 · fast slots 1 of 2 · load 5.0 · graphics memory 10.0 of 19.0 GB '
                               '· 13.0 GB free on the card, 1.0 GB of it promised to running jobs')
    assert state.first() == (f'next: #{big} big (train) waits for graphics memory: it needs 12.0 GB, 9.0 GB of our '
                             f'19.0 GB are left; room in about 1 hour, when #1 ends')
    assert [job['hold'] for job in state.jobs if job['id'] in (behind, big)] == ['after #1', 'memory']


# ------------------------------------------------------------------------------------------------ the database

def test_older_code_can_neither_join_nor_start_a_job(queue):
    """What a wrapper from before the one line writes: a row without a number."""
    with pytest.raises(q.sqlite3.IntegrityError, match='from before the one line'):
        queue.con.execute("INSERT INTO jobs (status) VALUES ('queued')")
    mine = queue.add()
    queue.con.execute('DROP TRIGGER jobs_start')
    queue.con.execute('UPDATE jobs SET priority = NULL')
    q.setup(queue.con)
    with pytest.raises(q.sqlite3.IntegrityError, match='--priority'):
        q.update(queue.con, mine, status='running', place='regular-1')
    q.update(queue.con, mine, status='interrupted', finished_ts=NOW)     # its end is recorded


def test_a_file_of_the_lanes_is_left_alone_until_the_cutover(tmp_path):
    con = q.sqlite3.connect(tmp_path / q.DB_NAME)
    con.execute('CREATE TABLE jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, status TEXT, lane TEXT)')
    con.commit()
    con.close()
    with pytest.raises(q.OldQueue, match='scripts/queue_cutover.py'):
        q.connect(tmp_path)
    con = q.reporter(tmp_path)
    assert [row['name'] for row in con.execute('PRAGMA table_info(jobs)')] == ['id', 'status', 'lane']
    con.close()


# ------------------------------------------------------------------------------------------------ the card

def test_the_card_is_read_from_nvidia_smi_or_not_at_all(monkeypatch):
    answers = {'--query-gpu=memory.total,memory.free': '24564, 10786\n',
               '--query-compute-apps=pid,used_memory': '11, 341\n12, 5426\n12, 100\n'}
    monkeypatch.setattr(gpu.subprocess, 'run', lambda command, **_: subprocess.CompletedProcess(
        command, 0, stdout=answers[command[1]]))
    read = gpu.read_card()
    assert (read.total, read.free, read.held([12, 13])) == (24564, 10786, 5526)
    for error in (FileNotFoundError('nvidia-smi'), subprocess.TimeoutExpired('nvidia-smi', 10),
                  subprocess.CalledProcessError(9, 'nvidia-smi')):
        def fail(*_, error=error, **__):
            raise error
        monkeypatch.setattr(gpu.subprocess, 'run', fail)
        assert gpu.read_card().free is None


def test_a_setup_is_its_recipe_and_its_code_not_its_comments(tmp_path):
    """A record of another recipe or of other code must not answer."""
    (tmp_path / 'a.py').write_text('"""Doc."""\ndef f(x):\n    """Doc."""\n    return x  # one\n')
    before = gpu.code_digest(['*.py'], tmp_path)
    (tmp_path / 'a.py').write_text('"""Other words."""\n\n\ndef f(x):\n    return x\n')
    assert gpu.code_digest(['*.py'], tmp_path) == before
    (tmp_path / 'a.py').write_text('def f(x):\n    return 2 * x\n')
    assert gpu.code_digest(['*.py'], tmp_path) != before
    key = gpu.setup('training', {'games': 28}, gpu.SERVE_CODE)['key']
    assert key == gpu.setup('training', {'games': 28}, gpu.SERVE_CODE)['key'] != gpu.setup(
        'training', {'games': 20}, gpu.SERVE_CODE)['key']

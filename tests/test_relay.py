"""``triforce.relay``: a route played in legs, each from the finishers of the leg before. Here the pieces it decides on,
the parents, the lineage and what is fitted from it, with games written by hand; that a kept game goes on byte for byte
is ``crates/env/tests/kept.rs``, and through the pool, below."""

import json
from collections import Counter

import pytest

from triforce import _native, arrivals, chain_hp, relay
from triforce.runner import RoomRecord, Route, RunResult, Runner, write_jsonl

from .conftest import REPO_STATES_DIR, SEGMENT_STATE, SEGMENT_STOP_STEP, require_state

ROUTE = 'hundred'
STEPS = _native.route_steps(ROUTE)
(_, SECOND), (_, THIRD) = relay.legs(ROUTE)[:2]
ON_THE_WAY = [step['index'] for step in STEPS if step['way'] in (None, 'clips')]
STOPPED = SECOND + 5
DOOR = arrivals.door_of_step(STEPS[STOPPED])


def game(piece: dict, seed: int, last=None, hearts=3.0, bombs=4) -> RunResult:
    """A game of ``piece`` that goes the route's way and dies on step ``last`` (None: it finishes the piece)."""
    end = piece['to']
    path = [i for i in ON_THE_WAY if i >= piece['from'] and (end is None or i < end) and (last is None or i <= last)]
    rooms = [RoomRecord(n, STEPS[i]['level'], f"0x{STEPS[i]['room']:02x}", STEPS[i]['in_cave'], STEPS[i]['specialist'],
                        health_in=hearts, bombs_in=bombs, keys_in=0, step=i, outcome='exit-correct')
             for n, i in enumerate(path)]
    if last is not None:
        rooms[-1].outcome = 'death'
        return RunResult(ROUTE, seed, 'failure', 'died in (somewhere)', rooms=rooms)
    if end is not None:
        at = STEPS[end]
        rooms.append(RoomRecord(len(rooms), at['level'], f"0x{at['room']:02x}", at['in_cave'], '-', health_in=hearts,
                                bombs_in=bombs, keys_in=0, outcome='milestone'))
    return RunResult(ROUTE, seed, 'success', 'reached it', rooms=rooms)


class Hand:
    """A ``Runner`` that plays nothing: ``ends(n, seed)`` says on which step the n-th game of a batch dies (None: it
    finishes; an exception's text: it ends in that error), and every game is kept at its steps as the engine keeps it."""

    def __init__(self, piece, ends, bombs=4, **held):
        self.piece, self.ends, self.bombs, self.held = piece, ends, bombs, held
        self.keep = self.harvest = self.act = None

    @staticmethod
    def provenance(route):
        return {'route': route.name}

    def run_many(self, route, seeds, on_result):
        for n, seed in enumerate(seeds):
            last = self.ends(n, seed)
            if isinstance(last, str):
                on_result(RunResult(ROUTE, seed, 'error', last))
                continue
            result = game(self.piece, seed, last, bombs=self.bombs, **self.held)
            for step in relay.course(result.to_dict(), self.piece, STEPS)['steps']:
                folder = self.keep / str(step)
                folder.mkdir(parents=True, exist_ok=True)
                # One bomb lent by the room, 41 rupees.
                counts = [[self.bombs + 1, 1, 0], [0, 0, 0], [41, 0, 0], [1, 0, 0]]
                (folder / f'{seed}.json').write_text(json.dumps({'cheats': {'held': counts}}))
            on_result(result)


def played(folder: relay.Relay, ends=lambda n, seed: None, **held) -> dict:
    """Plays all that is missing of the next piece by hand (``Hand``)."""
    piece = folder.next_piece()
    folder.play(Hand(piece, ends, **held), piece, folder.missing(piece))
    return piece


def first(share: float, dies_on: int = 5):
    """The first ``share`` of a hundred games finish, the others die on ``dies_on``."""
    return lambda n, seed: None if n < 100 * share else dies_on


@pytest.fixture(name='folder')
def _folder(tmp_path, monkeypatch) -> relay.Relay:
    """A relay of a hundred games a leg, every number of games a tenth of the real one's, on the shipped states."""
    for module, name in ((relay, 'MIN_PARENTS'), (relay, 'MAX_RUNS'), (relay, 'STOP_TRIES'), (arrivals, 'PER_DOOR')):
        monkeypatch.setattr(module, name, getattr(module, name) // 10)
    monkeypatch.setattr(relay, 'STATES_DIR', REPO_STATES_DIR)
    return relay.Relay.begin(tmp_path / 'relay', ROUTE, 'relay-test', 100, {'network': 'hand/made'})


def test_a_leg_ends_where_a_dungeon_does():
    found = relay.legs(ROUTE)
    assert len(found) == 9 and found[0][0] == 0 and found[-1][1] is None
    assert [STEPS[end - 1]['exit'] for _, end in found[:-1]] == ['triforce'] * 8
    assert all(a[1] == b[0] for a, b in zip(found, found[1:]))


def test_a_relay_goes_on_and_is_harvested_on_its_own_timing_alone(folder, tmp_path):
    here = relay._native.ZCORE_TIMING
    assert folder.state['timing'] == here
    folder.check_timing()
    other = 'V2' if here == 'V1' else 'V1'
    folder.state['timing'] = other
    folder.save()
    with pytest.raises(relay.RelayError, match=f'timing {other}, this process plays {here}'):
        folder.go(1.0, 1)
    with pytest.raises(relay.RelayError, match=f'timing {other}, this process plays {here}'):
        folder.harvest(tmp_path / 'out')


def test_every_finisher_is_a_parent_equally_often(folder):
    assert played(folder, first(0.3))['name'] == 'leg1'
    second = folder.next_piece()
    assert (second['name'], second['from'], second['to']) == ('leg2', SECOND, THIRD)
    assert (second['after'], second['at']) == ('leg1', SECOND)
    parents = folder.parents(second)
    used = Counter(parents.values())
    assert set(used) == set(range(30)) and set(used.values()) == {3, 4}
    assert set(parents) == set(folder.seeds(second)) and not set(parents) & set(folder.seeds(folder.pieces[0]))
    assert folder.start_of(second, 7) == str(folder.root / 'kept' / 'leg1' / str(SECOND) / '7.state')
    # The folder names them, and they stay. Of the games kept on the way only those a piece starts from are left.
    assert relay.Relay(folder.root).parents(second) == parents
    assert [path.name for path in (folder.root / 'kept' / 'leg1').iterdir()] == [str(SECOND)]


def thinning(*left: int):
    """Of each hundred games, ``left`` are still in it after step 3, step 4 and so on; the last of them finish."""
    return lambda n, seed: next((step for step, there in enumerate(left, 3) if seed % 100 >= there), None)


def test_too_few_parents_and_the_leg_plays_on(folder):
    few = thinning(61, 38, 24, 15, 10, 7, 5, 4, 3)
    played(folder, few)
    again = folder.next_piece()
    assert again['name'] == 'leg1' and again['runs'] == 200 and len(folder.missing(again)) == 100
    played(folder, few)
    assert folder.next_piece()['name'] == 'leg2'
    # A leg that has begun keeps its parents: the one before it may not change any more.
    folder.parents(folder.pieces[1])
    write_jsonl(folder.root / 'leg1.jsonl', [game(folder.pieces[0], 5000)], append=True)
    with pytest.raises(relay.RelayError, match='changed since'):
        folder.parents(folder.pieces[1])


def test_a_leg_never_goes_on_from_a_handful(folder):
    """Four finishers in the most games a leg may take, and every door passable: its worst door is treated as stopped,
    not the next leg started from four bags."""
    while folder.next_piece()['name'] == 'leg1':
        played(folder, thinning(61, 38, 24, 15, 10, 7, 5, 3, 2, 1))
    assert folder.piece('leg1')['runs'] == relay.MAX_RUNS and len(folder.finishers(folder.piece('leg1'))) == 4
    piece = folder.next_piece()
    assert (piece['name'], piece['after'], piece['at']) == ('leg1-planner-10', 'leg1', 10)
    assert len(set(folder.parents(piece).values())) == 20


def test_a_room_that_starves_the_leg_is_the_planners_at_once(folder):
    """A room most games leave another way (any%'s habit) isn't played on for four thousand games."""
    played(folder, thinning(90, 50, 4))         # steps 3, 4 and 5: 90%, 56% and 8% pass
    piece = folder.next_piece()
    assert piece['name'] == 'leg1-planner-5' and folder.piece('leg1')['runs'] == 100
    assert len(set(folder.parents(piece).values())) == 50


def stop_leg_two(folder, planner=0.0, loose=0.0) -> dict:
    """Step ``STOPPED`` of leg 2 stops its games; ``planner`` of the planner's tries get through, and where it is
    stopped ``loose`` of those with the choices drawn evenly. Returns the planner's piece."""
    played(folder, first(0.5), hearts=2.5, bombs=2)
    # 70 of the leg's games get to the door, one of them through it, and it dies behind it: under two in a hundred.
    played(folder, lambda n, seed: STOPPED + 1 if n < 1 else STOPPED if n < 70 else SECOND + 1, bombs=2, hearts=1.5)
    room = played(folder, first(planner, STOPPED))
    assert (room['kind'], room['from'], room['to']) == ('planner', STOPPED, STOPPED + 1)
    assert (room['after'], room['at'], room['name']) == ('leg2', STOPPED, f'leg2-planner-{STOPPED}')
    reached = [seed for n, seed in enumerate(folder.seeds(folder.piece('leg2'))) if n < 70]
    assert set(folder.parents(room).values()) == set(reached)
    if not planner:
        last = played(folder, first(loose, STOPPED))
        assert (last['kind'], last['from'], last['to']) == ('loose', STOPPED, STOPPED + 1)
        assert (last['after'], last['at']) == ('leg2', STOPPED)
    return room


def test_a_stopped_door_the_planner_opens(folder):
    room = stop_leg_two(folder, planner=0.2)
    onward = folder.next_piece()
    assert (onward['kind'], onward['from'], onward['to']) == ('plain', STOPPED + 1, THIRD)
    assert (onward['walked'], onward['behind'], onward['after']) == (None, None, room['name'])
    assert set(folder.check_lineage().values()) == {None}
    row = next(row for row in folder.doors() if row['step'] == STOPPED)
    assert (row['tries'], row['passed'], row['died']) == (70, 1, 69)            # the planner's tries stand apart
    assert row['planner'] == {'tries': 100, 'passed': 20, 'died': 80}


def test_a_door_the_planner_seldom_opens_is_played_until_it_has_the_parents(folder):
    """0:0x1e N to E (Dec 26): 40 of the planner's 1,000 games got through, and the walk's state was taken instead."""
    stop_leg_two(folder, planner=0.04)
    again = folder.next_piece()
    assert again['kind'] == 'planner' and again['runs'] == 200 and len(folder.missing(again)) == 100
    played(folder, first(0.04, STOPPED))
    onward = folder.next_piece()
    assert (onward['walked'], onward['after']) == (None, again['name'])
    assert len(set(folder.parents(onward).values())) == 8


def test_a_door_the_planner_never_opens_is_tried_with_the_choices_drawn_evenly(folder):
    """0:0x52 from N (Dec 26): one step S and the recorder, and all 2,000 games went back N."""
    stop_leg_two(folder, loose=0.3)
    onward = folder.next_piece()
    assert (onward['walked'], onward['behind'], onward['after']) == (None, None, f'leg2-loose-{STOPPED}')
    row = next(row for row in folder.doors() if row['step'] == STOPPED)
    assert (row['tries'], row['planner']['passed'], row['loose']) == (70, 0, {'tries': 100, 'passed': 30, 'died': 70})


def test_behind_a_door_nothing_opens_the_walk_goes_on_with_real_bags(folder, tmp_path):
    stop_leg_two(folder)
    onward = folder.next_piece()
    behind = arrivals.door_of_step(STEPS[STOPPED + 1])
    assert onward['walked'] == f'{_native.route_namespace(ROUTE)}_{behind}_0'
    assert (onward['from'], onward['to'], onward['behind']) == (STOPPED + 1, THIRD, DOOR)
    # Its games hold what the games that got to the door held: the hearts, and the counts less what a room lent.
    parent = folder.parents(onward)[folder.seeds(onward)[0]]
    assert (onward['after'], onward['at']) == ('leg2', STOPPED) and parent in folder.runs(folder.piece('leg2'))
    assert folder.start_of(onward, parent) == (onward['walked'], [3, 2, 0, 41])
    played(folder, hearts=2.0, bombs=5)
    third = folder.next_piece()
    assert (third['name'], third['walked'], third['behind']) == ('leg3', None, DOOR)
    played(folder)

    # A table of half a route would pass for the whole.
    out = tmp_path / 'table.json'
    fit = ['--relay', str(folder.root), '--out', str(out)]
    with pytest.raises(SystemExit):
        chain_hp.main(fit)
    folder.state['finished'] = 'by the test'
    folder.save()
    assert chain_hp.main(fit) == 0
    # Fitted: the unbroken arrivals alone; the doors behind say why they have none, and are estimated apart.
    table = json.loads(out.read_text())
    late = arrivals.door_of_step(STEPS[STOPPED + 3])
    unfitted = table['provenance']['mapping']['unfitted']
    assert table['doors'][DOOR] == {'hearts': [1.5] * 30, 'bombs': [2] * 30}        # 30 of the 70 that got to it
    assert late not in table['doors'] and f'behind the stopped door {DOOR}' in unfitted[late]
    assert table['provenance']['relay']['parents'][DOOR] == 50
    assert table['provenance']['model'] == 'relay-test' and chain_hp.table_problems(table, 'relay-test', ROUTE) == []
    assert set(table['doors']) | set(unfitted) == {arrivals.door_of_step(step) for step in STEPS[1:]}
    assert not set(table['doors']) & set(unfitted)
    estimates = folder.estimates()
    assert estimates[late]['estimated'] == f'behind door {DOOR}' and set(estimates[late]['bombs']) == {5}
    assert not set(estimates) & set(table['doors'])


def test_a_stop_at_a_pieces_first_step_is_played_from_its_own_start(folder):
    stop_leg_two(folder)
    walked = played(folder, lambda n, seed: STOPPED + 1)        # the walk's own state: nobody leaves its room
    room = folder.next_piece()
    assert (room['kind'], room['from']) == ('planner', STOPPED + 1)
    assert [room[key] for key in ('after', 'at', 'walked', 'behind')] == [
        walked[key] for key in ('after', 'at', 'walked', 'behind')]


def test_a_gap_in_the_lineage_is_refused(folder):
    played(folder)
    played(folder)
    folder.check_lineage()
    write_jsonl(folder.root / 'leg2.jsonl', [game(folder.piece('leg2'), 999_999)], append=True)
    with pytest.raises(relay.RelayError, match='1 games have no parent'):
        relay.Relay(folder.root).check_lineage()
    with pytest.raises(SystemExit):
        chain_hp.main(['--relay', str(folder.root)])


def test_games_that_ended_in_an_error_are_no_tries(folder):
    """A start the engine can't load says nothing of a room: the relay stops and decides nothing from it."""
    with pytest.raises(relay.RelayError, match='100 games ended in an error'):
        played(folder, lambda n, seed: 'no such state')
    with pytest.raises(relay.RelayError, match='delete'):
        folder.next_piece()
    assert [piece['name'] for piece in folder.pieces] == ['leg1'] and folder.tries(folder.pieces[0]) == {}
    # Mended, they are played again.
    folder.games_file(folder.pieces[0], errors=True).unlink()
    played(folder, lambda n, seed: 'once' if n < 3 else None)       # a few are left out and the relay goes on
    assert folder.next_piece()['name'] == 'leg2' and folder.tries(folder.pieces[0])[0]['tries'] == 97


def test_a_batch_counts_once_it_is_whole(folder):
    """The games of a stopped job that had ended are its short ones: they are kept and not counted until the others have
    been played."""
    piece = folder.next_piece()

    def killed(n, seed):
        if n == 3:
            raise KeyboardInterrupt
        return 5
    with pytest.raises(KeyboardInterrupt):
        folder.play(Hand(piece, killed), piece, list(range(40)))
    again = relay.Relay(folder.root)
    piece = again.next_piece()
    assert len(again.runs(piece)) == 3 and again.counted(piece) == {} and again.missing(piece)[0] == 3
    again.play(Hand(piece, first(1.0)), piece, again.missing(piece)[:20])
    assert again.counted(piece) == {}           # some of the first batch are still to come
    again.play(Hand(piece, first(1.0)), piece, again.missing(piece)[:20])
    assert len(again.counted(piece)) == 43


def test_a_game_that_left_the_route_is_told_from_one_that_stayed(folder):
    """A wrong way out of a room is that room's, wherever off the route the game ended and however."""
    piece = folder.next_piece()
    run = game(piece, 0, 5).to_dict()
    assert relay.course(run, piece, STEPS)['end'] == 'died'
    run['rooms'][-1]['outcome'] = 'exit-wrong'
    run['rooms'].append({**run['rooms'][-1], 'step': None, 'room': '0x01', 'outcome': 'death'})
    did = relay.course(run, piece, STEPS)
    assert did['end'] == 'strayed' and max(did['steps']) == 5


def test_a_game_that_leaves_out_a_part_of_the_route_did_not_play_it(folder):
    """The relay, Dec 26: 268 of 277 games left 0:0x1e by W instead of E, past 0x0f's hundred rupees, and were on the
    route again four steps from the candle's shop, which they could not pay. The room they left by is the one that stops
    them, not the shop."""
    piece = folder.next_piece()
    whole = game(piece, 0).to_dict()
    run = {**whole, 'rooms': [dict(room) for room in whole['rooms'] if room['step'] not in (6, 7)]}
    run['rooms'][5]['outcome'] = 'exit-wrong'
    did = relay.course(run, piece, STEPS)
    assert did['end'] == 'strayed' and max(did['steps']) == 5
    assert did['ahead'] == {room['index'] for room in run['rooms'][6:]}
    # Back where it left, it goes on as any other game.
    back = {**whole, 'rooms': [dict(room) for room in (*whole['rooms'][:6], whole['rooms'][9], *whole['rooms'][5:])]}
    back['rooms'][5]['outcome'] = back['rooms'][6]['outcome'] = 'exit-wrong'
    for index, room in enumerate(back['rooms']):
        room['index'] = index
    did = relay.course(back, piece, STEPS)
    assert did['end'] == 'won' and did['ahead'] == {6} and did['steps'].keys() == set(range(piece['to'] + 1))
    # No finisher, no arrival in what it left out or after.
    write_jsonl(folder.games_file(piece), [RunResult.from_dict(run)])
    folder.save()
    assert folder.finishers(piece) == [] and folder.tries(piece)[5] == {'tries': 1, 'strayed': 1}
    placed, mapping = folder.placed()
    assert max(row['step'] for row in placed) == 5 and mapping['left_out'][relay.AHEAD] > 0


def test_a_stretchs_other_way_is_no_part_left_out():
    clips, plain = ([step['index'] for step in STEPS if step['way'] == way] for way in ('clips', 'plain'))
    assert not relay.leaves_out(STEPS, clips[1], plain[3] + 1)          # the clip way, past the plain way's steps
    assert not relay.leaves_out(STEPS, clips[0] - 1, plain[0])          # the plain way, past the clip way's
    assert relay.leaves_out(STEPS, clips[0], plain[3] + 1) and relay.leaves_out(STEPS, clips[0] - 1, plain[3] + 1)
    assert relay.leaves_out(STEPS, 3, 5) and not relay.leaves_out(STEPS, 3, 4)


def test_a_game_the_engine_ends_for_what_it_left_behind_strayed(folder):
    """"went past (0, 0x0f) without the rupees" is booked on the room he left the wrong way: 0:0x1e's, on the route."""
    piece = folder.next_piece()
    run = game(piece, 0, 5).to_dict()
    run['reason'], run['rooms'][-1]['outcome'] = 'went past (0, 0x0f) without the rupees', 'missed'
    did = relay.course(run, piece, STEPS)
    assert did['end'] == 'strayed' and max(did['steps']) == 5


def test_a_game_that_walks_off_the_map_strayed(folder):
    """The engine ends it as an error (0:0x4e, E of the food's shop, has no family); it is the room's own miss."""
    piece = folder.next_piece()

    class OffTheMap(Hand):
        def run_many(self, route, seeds, on_result):
            for seed in seeds:
                result = game(piece, seed, 5)
                result.result, result.reason = 'error', f'Room (level 0, room 0x4e) {relay.NO_NETWORK} in game.yaml'
                on_result(result)
    folder.play(OffTheMap(piece, None), piece, folder.missing(piece))
    assert folder.runs(piece, errors=True) == {} and folder.tries(piece)[5] == {'tries': 100, 'strayed': 100}


def test_batches_fit_the_time_left(folder):
    piece = folder.next_piece()
    assert len(folder.batch(piece, 10, 40, begun=False)) == 40              # a job always plays something
    assert folder.batch(piece, 100, 40, begun=True) == []                   # of unknown speed, with little time
    piece['rate'] = [100, 50.0]
    assert len(folder.batch(piece, 40, 40, begun=True)) == 80 and folder.batch(piece, 10, 40, begun=True) == []


def test_the_clock_counts_killed_jobs_and_ends_the_relay(folder, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(relay.time, 'time', lambda: now[0])
    with folder.clock() as (_, tick):
        now[0] += 3600
        tick()
        # What a job killed here leaves behind.
        assert json.loads((folder.root / relay.RELAY).read_text())['seconds'] == 3600
        with pytest.raises(relay.RelayError, match='another job plays'):
            with relay.Relay(folder.root).clock():
                pass
        now[0] += relay.HOURS * 3600
    folder.go(7, 40)
    assert 'machine hours' in relay.Relay(folder.root).state['finished']


def test_a_half_written_game_is_played_again(folder):
    piece = folder.next_piece()
    path = folder.root / 'leg1.jsonl'
    write_jsonl(path, [game(piece, 0), game(piece, 1)])
    whole = path.read_bytes()
    path.write_bytes(whole + b'{"route": "hundr')
    assert list(folder.runs(piece)) == [0, 1] and folder.missing(piece)[0] == 2
    relay.whole_lines(path)
    assert path.read_bytes() == whole


def test_a_kept_run_goes_on_through_the_pool(scripted_models, states_dir, tmp_path):
    """The segment's winner, kept at its next room, goes on in another pool as the run that never stopped: the same
    records, its steps and frames counted on, and the files both left the same. The game's start is its own (another seed
    has none)."""
    start_from = str(require_state(SEGMENT_STATE))

    def run(route, seed, keep):
        runner = Runner(models_dir=scripted_models, max_steps=60, states_dir=states_dir, route='d2first', keep=keep)
        return runner.run(route, seed)
    unbroken = run(Route.load('d2first', start_from=start_from), 3, tmp_path / 'whole')
    kept = tmp_path / 'whole' / str(SEGMENT_STOP_STEP) / '3.state'
    assert kept.is_file() and kept.with_suffix('.json').is_file()
    starts = {3: str(kept)}
    route = Route.load('d2first', relay={'step': SEGMENT_STOP_STEP, 'randomize_rng': False, 'starts': starts})
    on = run(route, 3, tmp_path / 'on')
    assert on.rooms == unbroken.rooms[1:]
    assert (on.steps, on.frames, on.reason) == (unbroken.steps, unbroken.frames, unbroken.reason)
    left = {path.relative_to(tmp_path / 'on'): path.read_bytes() for path in (tmp_path / 'on').rglob('3.*')}
    assert all((tmp_path / 'whole' / name).read_bytes() == data for name, data in left.items())
    stray = run(route, 4, None)
    assert stray.result == 'error' and 'no start for seed' in stray.reason

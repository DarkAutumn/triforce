"""``triforce.chain_hp``: the fitted table of what chain runs arrive with, built from chain run jsonl files: the old
format (hearts by room) and, with ``--model`` (2.0.3.0), the hearts and bombs of a named model's whole games by door,
with what it was fitted from. An arrival's door is what its run's own record says, placed on today's route where the
chains' route and today's agree: never filed by its step number alone, never dropped without a word (the review of
``starts65``: 2.0.2.0's whole games numbered the route before route65's change)."""

import json

import pytest

from triforce import _native, arrivals, chain_hp
from triforce.runner import RoomRecord, RunResult, write_jsonl

ROUTE = 'd3first'
STEPS = _native.route_steps(ROUTE)
# Dungeon 1's 0x23 is entered from S and, four steps on (through 0x22 and the bow cellar 0x7f), from W: two doors of
# one room, both before any route change of 2.0.3.0.
SOUTH, WEST = (s['index'] for s in STEPS if (s['level'], s['room'], s['in_cave']) == (1, 0x23, False))


def _run(seed, *rooms):
    """A run whose rooms are (level, room, in_cave, health_in)."""
    return RunResult('d2first', seed, 'failure', rooms=[
        RoomRecord(i, level, room, in_cave, 'ow-start', health_in=health)
        for i, (level, room, in_cave, health) in enumerate(rooms)])


def test_profile_keys_rooms_and_sorts_arrival_hearts_over_files(tmp_path):
    first, second = tmp_path / 'a.jsonl', tmp_path / 'b.jsonl'
    write_jsonl(str(first), [_run(0, (0, '0x77', False, 3.0), (0, '0x77', True, 3.0), (0, '0x77', False, 2.5)),
                             _run(1, (1, '0x73', False, 1.5))])
    write_jsonl(str(second), [_run(2, (0, '0x77', False, 0.5), (1, '0x73', False, 2.0))])
    with open(second, 'a', encoding='utf-8') as file:
        file.write('\n   \n')                                  # blank lines are skipped
    profile = chain_hp.build_profile([str(first), str(second)])
    # Each run's first room is its start state, not an arrival.
    assert profile == {'0:0x77': [2.5], '0:0x77:cave': [3.0], '1:0x73': [2.0]}
    assert list(profile) == sorted(profile)
    assert chain_hp.build_profile([]) == {}


def test_a_segment_runs_start_room_is_not_an_arrival(tmp_path):
    """F133: a `--from 2_7ds_0` segment begins in 2:0x7d with the state file's health; only a later visit counts."""
    chain = tmp_path / 'segment.jsonl'
    write_jsonl(str(chain), [_run(0, (2, '0x7d', False, 3.0), (2, '0x7e', False, 2.5), (2, '0x7d', False, 1.5))])
    assert chain_hp.build_profile([str(chain)])['2:0x7d'] == [1.5]


def test_cli_writes_the_profile_atomically_and_prints_per_room_means(tmp_path, capsys):
    chain = tmp_path / 'chain.jsonl'
    write_jsonl(str(chain), [_run(0, (0, '0x77', False, 3.0), (2, '0x7d', False, 4.0)),
                             _run(1, (0, '0x77', False, 3.0), (2, '0x7d', False, 3.0))])
    out = tmp_path / 'profile.json'
    assert chain_hp.main([str(chain), '--out', str(out)]) == 0
    assert json.loads(out.read_text()) == {'2:0x7d': [3.0, 4.0]}
    assert sorted(p.name for p in tmp_path.iterdir()) == ['chain.jsonl', 'profile.json']     # no temp file left
    line, = capsys.readouterr().out.splitlines()
    assert line.split() == ['2:0x7d', '2', 'visits', 'mean', '3.50', 'hearts']


def _visit(index, step, hearts, bombs, outcome='exit-correct', room=None, number=None):
    """A room record of today's route step ``step`` (``room``: another room than the step's; ``number``: the step
    number the run's route gave it, default today's)."""
    at = STEPS[step]
    return RoomRecord(index, at['level'], room or f"0x{at['room']:02x}", at['in_cave'], at['specialist'],
                      health_in=hearts, bombs_in=bombs, step=step if number is None else number, outcome=outcome)


def _games(numbered=lambda step: step):
    """Six whole games walking today's route from the room before 1:0x23's south door to its west door (each room
    entered by the route's exit from the one before: 0x33, 0x23 from S, 0x22, the cellar 0x7f, 0x22, 0x23 from W),
    their steps numbered by ``numbered`` (an older route's numbers), and a seventh whose first exit is wrong and whose
    next room is off its step's."""
    runs = []
    for seed in range(6):
        rooms = [_visit(0, SOUTH - 1, 9.0, 8, number=numbered(SOUTH - 1))]  # the run's first room: its start
        for index, step in enumerate(range(SOUTH, WEST + 1), 1):
            hearts, bombs = {SOUTH: (4.0 - seed / 2, seed), WEST: (8.0, 7 - seed)}.get(step, (6.0, 3))
            rooms.append(_visit(index, step, hearts, bombs, 'death' if step == WEST else 'exit-correct',
                                number=numbered(step)))
        runs.append(RunResult(ROUTE, seed, 'failure', rooms=rooms))
    runs.append(RunResult(ROUTE, 6, 'failure', rooms=[
        _visit(0, SOUTH - 1, 9.0, 8, outcome='exit-wrong', number=numbered(SOUTH - 1)),
        _visit(1, SOUTH, 0.5, 0, number=numbered(SOUTH)),               # entered by a wrong exit: not the route's
        _visit(2, SOUTH + 1, 0.5, 0, outcome='death', room='0x24', number=numbered(SOUTH + 1))]))  # 0x24 from W
    return runs


def _whole_games(path, runs, **provenance):
    """A chain file of whole games from power on with its sidecar (``provenance`` over a whole game's)."""
    write_jsonl(str(path), runs)
    played = {'route': ROUTE, 'start_from': None, 'power_on': {'name': 'LINK', 'delay': None}, 'checkpoint': None,
              'stop_at': None, 'stop_step': None, 'version': '2.0.2.0', 'code': 'v2.0.2.0', 'data': 'abc',
              'models': [{'name': 'goriya', 'family': 'gen2-one', 'run': 'c1', 'checkpoint_sha1': 'f00'}],
              **provenance}
    sidecar = {'provenance': played, 'batches': [{'first_seed': 0, 'runs': len(runs), 'finished': True}]}
    path.with_name(path.name + '.meta.json').write_text(json.dumps(sidecar))
    return path


def _fit(tmp_path, runs, name='route-po.jsonl'):
    """The table ``main`` writes from ``runs``, and what it printed."""
    chain = _whole_games(tmp_path / name, runs)
    out = tmp_path / f'{name}.table.json'
    assert chain_hp.main(['--model', '2.0.2.0', '--route', ROUTE, str(chain), '--out', str(out)]) == 0
    return json.loads(out.read_text())


PASSED = [arrivals.door_of_step(STEPS[step]) for step in range(SOUTH, WEST + 1)]


def test_a_named_models_table_is_keyed_by_door_and_holds_each_arrivals_bombs(tmp_path, capsys):
    """The owner, Dec 3: "the hearts and bombs draws are refitted from 2.0.2.0's whole games by default". A room
    entered from two sides has an entry a side (M22); an arrival is a room entered by the route's own exit, filed
    under the door its run's own record says (the room, the side crossed from the room before, the visit counted
    along the run); its hearts and bombs stay together; what is left out is counted by reason."""
    assert PASSED == ['1_23s', '1_22e', '1_7fcave', '1_22c', '1_23w']
    table = _fit(tmp_path, _games())
    assert table['format'] == 2 and sorted(table['doors']) == sorted(PASSED)
    assert table['doors']['1_23s'] == {'hearts': [1.5, 2.0, 2.5, 3.0, 3.5, 4.0], 'bombs': [5, 4, 3, 2, 1, 0]}
    assert table['doors']['1_23w'] == {'hearts': [8.0] * 6, 'bombs': [2, 3, 4, 5, 6, 7]}
    provenance = table['provenance']
    assert (provenance['model'], provenance['route'], provenance['arrivals']) == ('2.0.2.0', ROUTE, 30)
    assert provenance['mapping'] == {'offset': 0, 'route_change': None, 'unfitted': {}, 'left_out': {
        arrivals.NOT_BY_THE_ROUTE: 1, arrivals.OFF_ITS_STEP: 1}}
    assert provenance['identity'] == arrivals.identity(ROUTE) and provenance['code']['version'] == _native.VERSION
    record, = provenance['chains']
    assert (record['file'], record['runs'], record['first_seed'], record['last_seed']) == ('route-po.jsonl', 7, 0, 6)
    assert (record['version'], record['route']) == ('2.0.2.0', ROUTE) and len(record['sha256']) == 64
    out = capsys.readouterr().out
    assert '1_23w' in out and f'1 {arrivals.OFF_ITS_STEP}' in out and f'1 {arrivals.NOT_BY_THE_ROUTE}' in out
    assert sorted(p.name for p in tmp_path.iterdir()) == ['route-po.jsonl', 'route-po.jsonl.meta.json',
                                                         'route-po.jsonl.table.json']

    # What the preflight asks about a table.
    assert chain_hp.table_problems(table, '2.0.2.0', ROUTE) == [] == chain_hp.table_problems(table, None, ROUTE)
    other, = chain_hp.table_problems(table, '2.0.3.1', ROUTE)
    assert "'2.0.2.0'" in other and "'2.0.3.1'" in other
    assert 'd2first' in chain_hp.table_problems(table, None, 'd2first')[0]
    table['provenance']['identity']['route_steps_sha256'] = '0' * 64
    changed, = chain_hp.table_problems(table, '2.0.2.0', ROUTE)
    assert "the route's steps" in changed
    old, = chain_hp.table_problems({'9:0x27': [1.0, 2.0]}, '2.0.2.0', ROUTE)
    assert 'old format' in old and 'no bombs' in old and "'2.0.2.0'" in old


def test_chains_of_an_older_route_are_remapped_or_left_out_by_reason_never_silently(tmp_path, capsys):
    """The review of ``starts65`` (P1): 2.0.2.0's whole games numbered the route before route65's change (292 steps;
    275 after), and the fit looked each arrival's step number up in today's route, dropping without a word every one
    whose room was not today's there. Each arrival is now keyed by its own record and placed where the two routes
    agree: a route whose numbers are all shifted by 6 is remapped door for door; one that parts from today's leaves
    out every arrival after the parting, counted, and today's doors from there on are unfitted with that reason."""
    plain = _fit(tmp_path, _games())
    shifted = _fit(tmp_path, _games(lambda step: step + 6), 'shifted.jsonl')
    assert shifted['doors'] == plain['doors'] and shifted['provenance']['arrivals'] == 30
    assert shifted['provenance']['mapping']['offset'] == -6 and shifted['provenance']['mapping']['route_change'] is None
    assert shifted['provenance']['mapping']['left_out'] == plain['provenance']['mapping']['left_out']

    # An older route with 6 steps more between 0x22 from E and the cellar: the two agree up to 0x22 from E only.
    parted = _fit(tmp_path, _games(lambda step: step + 6 if step > SOUTH + 1 else step), 'parted.jsonl')
    assert sorted(parted['doors']) == ['1_22e', '1_23s'] and parted['provenance']['arrivals'] == 12
    mapping = parted['provenance']['mapping']
    assert mapping['left_out'] == {arrivals.AFTER_THE_CHANGE: 18, arrivals.NOT_BY_THE_ROUTE: 1,
                                   arrivals.OFF_ITS_STEP: 1}
    assert mapping['route_change'] == {'step': SOUTH + 8, 'door': '1_7fcave', 'from': SOUTH + 2,
                                       'today': arrivals.door_of_step(STEPS[SOUTH + 8])}
    unfitted = mapping['unfitted']
    assert {'1_7fcave', '1_22c', '1_23w'} <= set(unfitted) and '1_23s' not in unfitted
    assert set(unfitted) == {arrivals.door_of_step(s) for s in STEPS[SOUTH + 2:]} - {
        arrivals.door_of_step(s) for s in STEPS[:SOUTH + 2]}
    assert all(why.startswith(arrivals.AFTER_THE_CHANGE) for why in unfitted.values())
    out = capsys.readouterr().out
    assert f'18 {arrivals.AFTER_THE_CHANGE}' in out
    assert any(line.split()[:2] == ['1_23w', 'unfitted:'] for line in out.splitlines())

    # A route none of whose doors is today's: nothing is placed, and the fit is refused saying why.
    away = [RunResult(ROUTE, seed, 'failure', rooms=[
        RoomRecord(index, 0, f'0x{room:02x}', False, 'ow-octorok', health_in=3.0, bombs_in=0, step=index,
                   outcome='exit-correct') for index, room in enumerate((0x70, 0x71, 0x72))]) for seed in range(6)]
    with pytest.raises(chain_hp.TableError, match='no arrival of the chains falls on route') as refused:
        chain_hp.fit('2.0.2.0', ROUTE, [str(_whole_games(tmp_path / 'away.jsonl', away))])
    assert f'12 {arrivals.AFTER_THE_CHANGE}' in str(refused.value)


def test_a_table_is_fitted_from_whole_games_only(tmp_path, capsys):
    """M24: the scopes from saved states brought 8 bombs to Digdogger where the whole game brings 4."""
    run = RunResult(ROUTE, 0, 'failure', rooms=[_visit(0, SOUTH - 1, 9.0, 8), _visit(1, SOUTH, 4.0, 8)])
    segment = _whole_games(tmp_path / 'd1.jsonl', [run], power_on=None, start_from='d3first_1_33s_0')
    out = tmp_path / 'table.json'
    for chain, why in [(segment, 'not console power on'),
                       (_whole_games(tmp_path / 'cut.jsonl', [run], stop_step=250), 'cut short'),
                       (_whole_games(tmp_path / 'other.jsonl', [run], route='d2first'), "not route d3first"),
                       (_whole_games(tmp_path / 'empty.jsonl', [RunResult(ROUTE, 0, 'failure', rooms=[])]),
                        'no arrival')]:
        with pytest.raises(SystemExit) as refused:
            chain_hp.main(['--model', '2.0.2.0', '--route', ROUTE, str(chain), '--out', str(out)])
        assert refused.value.code == 2 and why in capsys.readouterr().err, why
    bare = tmp_path / 'bare.jsonl'
    write_jsonl(str(bare), [run])
    with pytest.raises(chain_hp.TableError, match='no provenance sidecar'):
        chain_hp.fit('2.0.2.0', ROUTE, [str(bare)])
    assert not out.exists()
    # Without --model the old table is written as before, from any chain.
    assert chain_hp.main([str(segment), '--route', ROUTE, '--out', str(out)]) == 0
    assert json.loads(out.read_text()) == {'1:0x23': [4.0]}


def test_a_table_is_taken_over_onto_a_new_walk_of_the_same_steps_alone(tmp_path):
    """The lead, Dec 26: the 100% route is walked again on the second console timing, and what Link arrives with doesn't
    depend on it. The table then says both walks and why; a route with other steps needs a fit of its own."""
    fitted = _fit(tmp_path, _games())
    path = tmp_path / 'table.json'

    def stamped(identity: dict) -> dict:
        path.write_text(json.dumps({**fitted, 'provenance': {**fitted['provenance'], 'identity': identity}}))
        assert chain_hp.main(['--stamp', str(path), '--why', 'another timing']) == 0
        return json.loads(path.read_text())
    today = fitted['provenance']['identity']
    older = {**today, 'entry_states_sha256': '0' * 64}
    table = stamped(older)
    assert table['doors'] == fitted['doors'] and chain_hp.table_problems(table, '2.0.2.0', ROUTE) == []
    before, = table['provenance']['stamped']
    assert (before['identity'], before['why']) == (older, 'another timing') and 'relay' not in table['provenance']
    for said, timing in (({}, 'V1'), ({'timing': 'V2'}, 'V2')):     # a relay that said none played the first
        relay = {**fitted['provenance'], 'identity': older, 'relay': said}
        assert chain_hp.stamp({**fitted, 'provenance': relay}, 'x')['provenance']['relay'] == {'timing': timing}
    for identity in (today, {**older, 'route_steps_sha256': '0' * 64}):
        with pytest.raises(SystemExit):
            stamped(identity)
    del fitted['provenance']['route']
    with pytest.raises(chain_hp.TableError):
        chain_hp.stamp(fitted, 'another timing')

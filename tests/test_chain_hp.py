"""``triforce.chain_hp``: the fitted table of what chain runs arrive with, built from chain run jsonl files: the old
format (hearts by room) and, with ``--model`` (2.0.3.0), the hearts and bombs of a named model's whole games by door,
with what it was fitted from."""

import json

import pytest

from triforce import _native, arrivals, chain_hp
from triforce.runner import RoomRecord, RunResult, write_jsonl

ROUTE = 'd3first'
STEPS = _native.route_steps(ROUTE)
# Patra's 9:0x27 is entered from W and, later, from N: two doors of one room.
WEST, NORTH = (s['index'] for s in STEPS if (s['level'], s['room']) == (9, 0x27))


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


def _visit(index, step, hearts, bombs, outcome='exit-correct', room=None):
    """A room record of route step ``step`` (``room``: another room than the step's, a visit off the route)."""
    at = STEPS[step]
    return RoomRecord(index, at['level'], room or f"0x{at['room']:02x}", at['in_cave'], at['specialist'],
                      health_in=hearts, bombs_in=bombs, step=step, outcome=outcome)


def _whole_games(path, runs, **provenance):
    """A chain file of whole games from power on with its sidecar (``provenance`` over a whole game's)."""
    write_jsonl(str(path), runs)
    played = {'route': ROUTE, 'start_from': None, 'power_on': {'name': 'LINK', 'delay': None}, 'checkpoint': None,
              'stop_at': None, 'stop_step': None, 'version': '2.0.2.0', 'code': 'v2.0.2.0', 'data': 'abc',
              'models': [{'name': 'patra', 'family': 'gen2-one', 'run': 'c1', 'checkpoint_sha1': 'f00'}],
              **provenance}
    sidecar = {'provenance': played, 'batches': [{'first_seed': 0, 'runs': len(runs), 'finished': True}]}
    path.with_name(path.name + '.meta.json').write_text(json.dumps(sidecar))
    return path


def test_a_named_models_table_is_keyed_by_door_and_holds_each_arrivals_bombs(tmp_path, capsys):
    """The owner, Dec 3: "the hearts and bombs draws are refitted from 2.0.2.0's whole games by default". A room
    entered from two sides has an entry a side (M22); an arrival is a room of the route entered by the route's own
    exit; its hearts and bombs stay together."""
    assert arrivals.door_of_step(STEPS[WEST]) == '9_27w' and arrivals.door_of_step(STEPS[NORTH]) == '9_27n'
    runs = [RunResult(ROUTE, seed, 'failure', rooms=[
        _visit(0, WEST - 1, 9.0, 8),                             # the run's first room: its start, no arrival
        _visit(1, WEST, 4.0 - seed / 2, seed),
        _visit(2, NORTH, 8.0, 7 - seed, outcome='death')]) for seed in range(6)]
    runs.append(RunResult(ROUTE, 6, 'failure', rooms=[
        _visit(0, WEST - 1, 9.0, 8, outcome='exit-wrong'),
        _visit(1, WEST, 0.5, 0),                                 # entered by a wrong exit: not the route's door
        _visit(2, NORTH, 0.5, 0, room='0x26')]))                 # the step's number on another room: off the route
    chain = _whole_games(tmp_path / 'route-po.jsonl', runs)
    out = tmp_path / 'table.json'
    assert chain_hp.main(['--model', '2.0.2.0', '--route', ROUTE, str(chain), '--out', str(out)]) == 0
    table = json.loads(out.read_text())
    assert table['format'] == 2 and sorted(table['doors']) == ['9_27n', '9_27w']
    assert table['doors']['9_27w'] == {'hearts': [1.5, 2.0, 2.5, 3.0, 3.5, 4.0], 'bombs': [5, 4, 3, 2, 1, 0]}
    assert table['doors']['9_27n'] == {'hearts': [8.0] * 6, 'bombs': [2, 3, 4, 5, 6, 7]}
    provenance = table['provenance']
    assert (provenance['model'], provenance['route'], provenance['arrivals']) == ('2.0.2.0', ROUTE, 12)
    assert provenance['identity'] == arrivals.identity(ROUTE) and provenance['code']['version'] == _native.VERSION
    record, = provenance['chains']
    assert (record['file'], record['runs'], record['first_seed'], record['last_seed']) == ('route-po.jsonl', 7, 0, 6)
    assert (record['version'], record['route']) == ('2.0.2.0', ROUTE) and len(record['sha256']) == 64
    assert '9_27w' in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == ['route-po.jsonl', 'route-po.jsonl.meta.json', 'table.json']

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


def test_a_table_is_fitted_from_whole_games_only(tmp_path, capsys):
    """M24: the scopes from saved states brought 8 bombs to Digdogger where the whole game brings 4."""
    run = RunResult(ROUTE, 0, 'failure', rooms=[_visit(0, WEST - 1, 9.0, 8), _visit(1, WEST, 4.0, 8)])
    segment = _whole_games(tmp_path / 'd9.jsonl', [run], power_on=None, start_from='d3first_9_22s_0')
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
    assert json.loads(out.read_text()) == {'9:0x27': [4.0]}

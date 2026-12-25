"""scripts/clean_games.py and clean_report.py: the slim record, a stored game cut where the limits would have ended it, a
run's folder and queueing, and the report's counts, on synthetic chain records (the games themselves: the chain's own
tests, ``crates/env/tests/bomb_on_demand.rs`` and ``chain_explore.rs``, and ``clean_games.py prove``)."""
import importlib
import sys
from pathlib import Path

import pytest

from triforce import _native

ROOT = Path(__file__).resolve().parents[1]
STEPS = _native.route_steps('d3first')
D3 = next(i for i, step in enumerate(STEPS) if step['exit'] == 'triforce')      # Dungeon 3's triforce, the first


@pytest.fixture(scope='module', name='tool')
def fixture_tool():
    sys.path.insert(0, str(ROOT / 'scripts'))
    try:
        yield importlib.import_module('clean_games')
    finally:
        sys.path.remove(str(ROOT / 'scripts'))


def room(step, steps=10, outcome='exit-correct', **fields):
    at = STEPS[step]
    return {'step': step, 'level': at['level'], 'room': f"0x{at['room']:02x}", 'in_cave': at['in_cave'],
            'outcome': outcome, 'steps': steps, 'frames': 20 * steps, 'health_in': 3.0, 'health_out': 3.0, 'bombs_in': 4,
            'bombs_out': 4, 'bomb_picked_up': 0, 'bombs_used': 0, 'cheated_bombs': 0, 'cheated_keys': 0,
            'cheated_rupees': 0, 'hits': 0, **fields}


def game(seed, rooms, result='failure', reason='died in (level 0, room 0x77)'):
    return {'seed': seed, 'result': result, 'reason': reason, 'steps': sum(r['steps'] for r in rooms),
            'frames': sum(r['frames'] for r in rooms), 'wrong_exits': 0, 'retreats': 0, 'rooms': rooms}


def won(seed, rooms):
    return game(seed, [*rooms, room(len(STEPS) - 1, 0, 'milestone')], 'success', 'the game ended in (level 9, room 0x32)')


def decided(run):
    """The frame of each decision of a synthetic game: 20 frames an action."""
    return [20 * i for i in range(run['steps'])]


def test_a_slim_record_says_how_and_where_a_game_ended(tool):
    cheat = tool.slim(game(5, [room(0), room(1, bombs_in=0, bombs_out=0, bombs_used=1, cheated_bombs=1,
                                             outcome='cheated')], reason='cheated: 1 bombs in ..., frame 400'))
    assert (cheat['end'], cheat['item'], cheat['count'], cheat['step'], cheat['frames']) == ('cheat', 'bombs', 1, 1, 400)
    assert dict(zip(tool.VISIT, cheat['visits'][1]))['laid'] == 1 and len(cheat['visits']) == 2
    win = tool.slim(won(6, [room(0)]))
    assert win['end'] == 'win' and len(win['visits']) == 1, "the milestone is no visit"
    stuck = tool.slim(game(7, [room(0, outcome='stuck')], reason='room-limit: x took 10 actions in y (limit 10)'))
    assert stuck['end'] == 'room-limit'


def test_a_stored_game_is_cut_at_whichever_limit_comes_first(tool):
    """The first cheat on the action it was spent, the limit's action in a room, a cheat on that very action before
    it, and a game neither reaches whole."""
    rooms = [room(0), room(1, 30, cheated_bombs=1, bombs_in=2, bombs_used=5), room(2, 200)]
    run = won(1, rooms)
    # The cheat is counted after the 25th action, 15 into the second room.
    record = tool.cut(run, [(500, 'bombs', 1), (700, 'bombs', 1)], decided(run), 100)
    assert (record['end'], record['item'], record['steps'], record['frames'], record['step']) == (
        'cheat', 'bombs', 25, 500, 1)
    last = dict(zip(tool.VISIT, record['visits'][-1]))
    assert (last['steps'], last['frames'], last['outcome'], last['laid'], last['bombs_out']) == (15, 300, 'cheated', 3, 0)
    record = tool.cut(run, [(500, 'bombs', 1)], decided(run), 12)
    assert (record['end'], record['steps'], record['frames'], record['step']) == ('room-limit', 22, 440, 1)
    assert tool.cut(run, [(500, 'bombs', 1)], decided(run), 15)['end'] == 'cheat', "both on one action"
    clean = won(2, [room(0), room(1, 100)])
    assert tool.cut(clean, [], decided(clean), 100) == tool.slim(clean), "left on the limit's own action: not stuck"
    assert tool.cut(clean, [], decided(clean), 99)['end'] == 'room-limit'


def test_played_and_stored_games_are_compared_up_to_the_cut(tool):
    run = game(1, [room(0), room(1, 30, bombs_used=3, hits=2)])
    stored = tool.cut(run, [(400, 'keys', 1)], decided(run), 100)
    played = tool.slim(game(1, [room(0), room(1, 10, cheated_keys=1, outcome='cheated')]))
    assert tool.differences(played, stored) == [], "the rest of the room's visit is not compared"
    played['frames'] += 1
    assert tool.differences(played, stored) == ['frames 401 (stored 400)']


def test_a_win_is_named_by_the_boards_clock(tool, tmp_path):
    kept = tool.file_win(b'x', {'seed': 6799, 'frames': 108066}, tmp_path)       # the record run of 2.0.6.0
    assert kept == {'board_frames': 108067, 'seconds': 1798.155, 'file': '29m58s155_seed06799.tfreplay'}
    assert [path.name for path in tmp_path.iterdir()] == [kept['file']]


def test_a_win_measured_a_frame_shorter_is_renamed(tool, tmp_path):
    """``retime``: the file and its record move together, every other record and file stays as it was."""
    (tmp_path / 'wins').mkdir()
    games = tmp_path / 'games' / '00001.jsonl'
    games.parent.mkdir()
    records = [{'seed': seed, 'end': 'win', **tool.file_win(b'%d' % seed, {'seed': seed, 'frames': 109903},
                                                            tmp_path / 'wins')} for seed in (1, 2)]
    records.append({'seed': 3, 'end': 'death'})
    games.write_text(''.join(tool.json.dumps(record) + '\n' for record in records))
    old, new = '30m28s722_seed00002.tfreplay', '30m28s705_seed00002.tfreplay'
    assert tool.retime(tmp_path, {1: 109904, 2: 109903}) == {old: new}
    assert tool.read_games(games) == [records[0], {**records[1], 'board_frames': 109903, 'seconds': 1828.705,
                                                   'file': new}, records[2]]
    assert {path.name: path.read_bytes() for path in (tmp_path / 'wins').iterdir()} == {records[0]['file']: b'1', new: b'2'}
    assert tool.retime(tmp_path, {2: 109903}) == {}


def test_a_run_goes_on_where_its_records_end(tool, tmp_path, capsys, monkeypatch):
    """``start`` queues the chunks with games missing, each behind the one a lane before, then ``finish``; a line a
    crash cut short is taken off; other settings for a run that has begun are refused."""
    monkeypatch.setattr(tool, 'live_chunks', lambda out: {})
    calls = []

    def ran(command, **_):
        calls.append(command)
        return type('Done', (), {'stdout': f'{100 + len(calls)}\n'})
    monkeypatch.setattr(tool.subprocess, 'run', ran)
    options = ['--first-seed', '10', '--runs', '10', '--chunk', '2', '--team', 'T']
    assert tool.main(['start', str(tmp_path), *options]) == 0
    jobs = calls[1:]
    after = [job[job.index('--after') + 1] if '--after' in job else None for job in jobs]
    assert after == [None, None, '102', '103', '104', '102,103,104,105,106']
    assert [job[-1] for job in jobs[:5]] == ['10', '12', '14', '16', '18'] and jobs[5][-2] == 'finish'
    games = tmp_path / 'games' / '00010.jsonl'
    games.parent.mkdir()
    games.write_text('{"seed":10}\n{"seed":11}\n')
    (tmp_path / 'games' / '00012.jsonl').write_text('{"seed":12}\n{"see')
    calls.clear()
    assert tool.main(['start', str(tmp_path)]) == 0
    assert [job[-1] for job in calls[1:-1]] == ['12', '14', '16', '18']
    assert tool.read_games(tmp_path / 'games' / '00012.jsonl', repair=True) == [{'seed': 12}]
    assert (tmp_path / 'games' / '00012.jsonl').read_text() == '{"seed":12}\n'
    with pytest.raises(SystemExit, match='other settings \\(max_room_steps\\)'):
        tool.main(['start', str(tmp_path), '--max-room-steps', '900'])
    capsys.readouterr()


def test_the_report_counts_ends_rooms_dungeons_and_bombs(tool, tmp_path):
    report = tool.clean_report
    to_d3 = [room(step) for step in range(D3 + 1)]
    after = D3 + 1
    runs = [won(1, to_d3), won(2, [room(0, 700), *to_d3[1:]]),
            game(3, [*to_d3, room(after, outcome='death')]),
            game(4, [room(0), room(0, outcome='death')]),
            game(5, [room(0, bomb_picked_up=1, bombs_in=0, bombs_out=2, bombs_used=2),
                     room(1, outcome='cheated', bombs_in=2, bombs_out=0, bombs_used=3, cheated_bombs=1)]),
            game(6, [room(0, 1000, outcome='stuck')], reason='room-limit: x'),
            game(7, [room(0)], reason='x left the route into untagged (level 0, room 0x30)')]
    records = [tool.slim(run) for run in runs]
    for record in records:
        if record['end'] == 'win':
            record.update(tool.win_time(record['frames'] + 107_000, record['seed']))
    assert [report.group(r['end']) for r in records] == ['clean win', 'clean win', 'died', 'died', 'cheated', 'stuck',
                                                         'left the route']
    places = report.by_place(records)
    start = (0, tool.full_runs.room_key(room(0)))
    assert (places[start]['visits'], places[start]['games'], places[start]['ends']['death']) == (8, 7, 1)
    assert report.bombs(records[4]) == (1, 4, 4), "one drop of 4, 4 of his own laid, the cheated one not counted"
    assert report.longest_stay(records[1])[0] == 700
    spec = {'team': 'T', 'route': 'd3first', 'runs': 7, 'limits': {'max_room_steps': 1000}}
    path = report.write(tmp_path, records, spec)
    text = path.read_text()
    assert '| **clean win** | 2 | 28.57 ± 17.07 |' in text and 'Not finished' not in text
    assert '| Dungeon 3 | 3 | 42.86 ± 18.70 | 42.86 ± 18.70 | 1 | 1 | 1 | 1 |' in text
    assert 'Games stopped at 1000 actions in a room: 1.' in text
    assert {p.name for p in path.parent.iterdir()} == {'report.md', 'ends.svg', 'win-times.svg', 'runs.csv', 'rooms.csv'}
    lines = (path.parent / 'runs.csv').read_text().splitlines()
    assert len(lines) == 8 and lines[5].startswith('5,cheated,cheat,bombs,')
    assert 'Not finished: 3 of 7 games.' in report.markdown(records[:3], spec)

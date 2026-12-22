"""Judging a teacher (``triforce.lab.teacher``, docs/lab.md "Judging a teacher") on small synthetic records: every
episode of an arrival counts; a total is the exact sum of its doors; a difference is paired by arrival and carries its
standard error; every column names its code and a time gap between two codes is flagged; the order is wins and deaths,
then time, then the rest; and 2.0.6.0's stored reads give its settled numbers again (where that folder is)."""

import json
import math
from pathlib import Path

import pytest

from triforce.lab.teacher import records, stats, tables

S1RUN206 = Path.home() / 'git/triforce-gen69/target/s1run206'


def _joint(kind: int, direction: int = 0, duration: int = 0) -> str:
    return f"{kind * 32 + direction * 4 + duration:02x}"


def state(door: str, game: int, index: int = 7) -> str:
    return f"d3first_{door}_h{game}_{index}"


def record(start: str, seed: int, frames: int = 300, *, ending: str = 'exit-correct', hits: int = 0,
           actions: str = '', bombs: int = 0, nothing: int = 0, hearts=(0, 0), fairies=(0, 0),
           health=(3.0, 3.0), room=(3, 0x59)) -> dict:
    """One episode as ``evaluate`` records it (the fields the judging reads)."""
    return {'start_state': start, 'room': [room[0], room[1], False], 'seed': seed, 'ending': ending,
            'success': ending == 'exit-correct', 'outcome': 'success' if ending == 'exit-correct' else 'failure',
            'frames': frames, 'start_health': health[0], 'health': health[1], 'entry': 'N',
            'hearts': {'dropped': hearts[0], 'taken': hearts[1]},
            'visits': [{'level': room[0], 'room': room[1], 'in_cave': False, 'frames': frames, 'hits': hits,
                        'health_lost': 0.5 * hits, 'decisions': {'actions': actions}, 'bomb_placed': bombs,
                        'bomb_misses': nothing, 'cheated_bombs': 0, 'bomb_dropped': 0, 'bomb_drop_taken': 0,
                        'drops': {'fairy': fairies[0]}, 'pickups': {'fairy': fairies[1]}}]}


def write_read(folder: Path, family: str, episodes: list, *, code: str = 'v2-1-gaaaaaaa', seed: int = 3000,
               each: int = 1, checkpoint: str = '/store/runs/gen9-x/r1/ckpt.pt', sha1: str = 'a' * 40) -> Path:
    """A read's folder as 2.0.6.0's ``arrive.py`` wrote it: FAMILY.json holding the records."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{family}.json').write_text(json.dumps({
        'specialist': family, 'checkpoint': checkpoint, 'checkpoint_sha1': sha1, 'code': code, 'version': '2.0.9.0',
        'seed': seed, 'episodes_per_state': each, 'act': 'temperature:0.5+relax:16', 'records': episodes}))
    return folder


def plays(door: str, arrivals: int, each: int, frames, wins=lambda a, k: True, seed: int = 3000, **more) -> list:
    """``each`` episodes of each of ``arrivals`` arrivals at ``door``, seeds running on from ``seed`` as the
    evaluation numbers them; ``frames(a, k)`` and ``wins(a, k)`` by arrival and episode."""
    found = []
    for a in range(arrivals):
        for k in range(each):
            found.append(record(state(door, a), seed + a * each + k, frames(a, k),
                                ending='exit-correct' if wins(a, k) else 'death', **more))
    return found


# ------------------------------------------------------------------------------------------------ records

def test_a_state_names_its_door_and_its_game():
    assert records.door_of('d3first_3_59n_h1006_67') == ('3_59n', (1006, 67))
    assert records.door_of('d3first_0_37c_v2_h12_3') == ('0_37c_v2', (12, 3))
    assert records.door_of('d3first_3_7be_0') == ('3_7be', None)            # a walked start state
    assert records.door_of('3_0fcave_h5_9') == ('3_0fcave', (5, 9))
    assert records.door_label('3_59n') == {'step': None, 'room': '3x59', 'entry': 'N', 'family': None}
    assert records.door_label('3_0fcave')['room'] == '3x0fc'
    assert records.door_label('3_69c')['entry'] == 'cave'
    assert records.teacher_of('/s/runs/gen7-rooms/r1/checkpoints/it001274/ckpt.pt') == 'gen7-rooms/r1@it1274'
    assert records.teacher_of('/s/runs/gen7-darknut/c1/ckpt.pt') == 'gen7-darknut/c1'


def test_every_episode_of_an_arrival_counts(tmp_path):
    """Three episodes an arrival: 2.0.6.0's sweep summary kept the first of each (``setdefault`` on the state), so
    "3 an arrival" was judged on 1.  Here arrival 0 wins its first episode and loses the other two, arrival 1 loses
    its first and wins the other two: the first episodes alone say 1 of 2 at 300 frames, the six say 3 of 6 and a
    median of 500."""
    episodes = plays('3_59n', 2, 3, frames=lambda a, k: [300, 500, 700][k] if a else 300,
                     wins=lambda a, k: (k == 0) if a == 0 else (k > 0))
    read = records.load(write_read(tmp_path / 'r', 'darknut', episodes, each=3), 'new')
    assert len(read.rows) == 6
    assert [row['seed'] for row in read.rows] == [3000, 3001, 3002, 3003, 3004, 3005]
    found = tables.table(read, [], doors={})
    cell = found['rows'][0]['cells']['new']
    assert (cell['runs'], cell['arrivals'], cell['won'], cell['deaths']) == (6, 2, 3, 3)
    assert cell['p50'] == 500                                   # of 300 (arrival 0), 500 and 700 (arrival 1)
    assert found['totals']['new']['won'] == 3 and found['totals']['new']['runs'] == 6
    assert '3/6 (50.0%)' in tables.markdown(found)


def test_one_read_given_twice_is_refused(tmp_path):
    folder = write_read(tmp_path / 'r', 'darknut', plays('3_59n', 2, 1, frames=lambda a, k: 300))
    with pytest.raises(records.ReadError, match='twice'):
        records.load(f"{folder},{folder}")
    with pytest.raises(records.ReadError, match='no such read folder'):
        records.load(tmp_path / 'nothing')


def test_a_total_is_the_exact_sum_of_its_doors_printed_to_the_half_frame(tmp_path):
    """Two winning runs at a door put its median on a half frame; the total keeps it and the door prints it, so the
    column adds up (2.0.6.0 quoted 7,689 for doors that sum to 7,687: each door had been rounded first)."""
    episodes = (plays('3_59n', 2, 1, frames=lambda a, k: [867, 868][a])
                + plays('3_5bw', 2, 1, frames=lambda a, k: [848, 851][a], seed=3100)
                + plays('3_5bs', 3, 1, frames=lambda a, k: [499, 499, 502][a], seed=3200))
    read = records.load(write_read(tmp_path / 'r', 'darknut', episodes), 'new')
    found = tables.table(read, [], doors={})
    medians = {row['door']: row['cells']['new']['p50'] for row in found['rows']}
    assert medians == {'3_59n': 867.5, '3_5bw': 849.5, '3_5bs': 499}
    assert found['totals']['new']['p50_sum'] == 2216.0          # not 868 + 850 + 499 = 2,217
    text = tables.markdown(found)
    assert 'p50 867.5' in text and 'p50 849.5' in text and 'p50 499 ' in text and 'p50 2,216 ' in text
    assert stats.frames(7581.5) == '7,581.5' and stats.frames(7687.0) == '7,687' and stats.signed(-105.5) == '-105.5'


# ------------------------------------------------------------------------------------------------ differences

def test_a_difference_is_paired_by_arrival_where_both_played_the_same_arrivals(tmp_path):
    """Twenty arrivals, three runs each; arrivals 0-3 are hard for both sides (each loses all three there) and the
    candidate loses one more run.  Paired, the arrivals' own spread cancels; a reference on other arrivals is
    two-sample and its error larger."""
    hard = lambda a, k: a >= 4                                              # noqa: E731
    new = plays('3_59n', 20, 3, frames=lambda a, k: 300, wins=lambda a, k: hard(a, k) and (a, k) != (4, 0))
    old = plays('3_59n', 20, 3, frames=lambda a, k: 300, wins=hard)
    a = records.load(write_read(tmp_path / 'new', 'darknut', new, each=3), 'new')
    b = records.load(write_read(tmp_path / 'old', 'darknut', old, each=3), 'old')
    paired = stats.ratio_diff(a.rows, b.rows, tables.won)
    assert paired['paired'] and paired['diff'] == pytest.approx(-1 / 60)
    assert paired['se'] == pytest.approx(1 / 60)                # one arrival differs, by one run of sixty
    other = [dict(row, state=row['state'] + 'x') for row in b.rows]            # the same play on other arrivals
    unpaired = stats.ratio_diff(a.rows, other, tables.won)
    assert not unpaired['paired'] and unpaired['se'] > 5 * paired['se']
    rate, error = stats.ratio(b.rows, tables.won)
    assert rate == pytest.approx(0.8)
    assert error == pytest.approx(math.sqrt(20 / 19 * (4 * 0.04 ** 2 + 16 * 0.01 ** 2)))   # over arrivals, not runs
    assert error > math.sqrt(0.8 * 0.2 / 60)                    # three runs of one arrival are not three trials


def test_a_table_gives_each_difference_its_standard_error_and_flags_the_slow_and_the_losing(tmp_path):
    fast = plays('3_59n', 40, 2, frames=lambda a, k: 300 + a) + plays('3_5bw', 40, 2, lambda a, k: 500, seed=4000)
    slow = (plays('3_59n', 40, 2, frames=lambda a, k: 400 + a, wins=lambda a, k: a >= 10)
            + plays('3_5bw', 40, 2, lambda a, k: 503, seed=4000))
    new = records.load(write_read(tmp_path / 'new', 'darknut', slow, each=2), 'new')
    old = records.load(write_read(tmp_path / 'old', 'darknut', fast, each=2), 'old')
    found = tables.table(new, [old], doors={'3_59n': {'step': 13, 'room': '3x59', 'entry': 'N', 'family': 'darknut'},
                                             '3_5bw': {'step': 19, 'room': '3x5b', 'entry': 'W', 'family': 'darknut'}})
    first, second = found['rows']
    assert (first['step'], second['step']) == (13, 19)
    diff = first['diffs']['old']
    assert diff['wins']['diff'] == pytest.approx(-0.25) and diff['wins']['se'] > 0 and diff['wins']['paired']
    assert diff['p50']['diff'] == pytest.approx(105) and diff['p50']['se'] is not None
    assert first['flags'] == ['old: WINS -25.0 points', 'old: SLOW p50 +105, p90 +101']
    assert second['flags'] == []                # 3 frames: under a door's scroll jitter, whatever the error
    against = found['against']['old']
    assert against['doors'] == 2 and against['a']['won'] == 140 and against['b']['won'] == 160
    assert against['p50']['diff'] == pytest.approx(108) and against['p50']['se'] > 0
    text = tables.markdown(found)
    assert 'wins 140 of 160 (87.50%) against 160 of 160 (100.00%)' in text and 'paired by arrival' in text
    assert tables.markdown(found, only_flags=True).count('| 13 |') == 1
    assert '| 19 |' not in tables.markdown(found, only_flags=True)


def test_every_column_names_its_code_and_a_time_gap_between_two_codes_is_flagged(tmp_path):
    """Each side of 2.0.6.0's tables played its own generation's code, and the engine's faster Ganon opening read as
    the teacher's gain.  The head names each column's code; a door whose time differs clearly, either way, between
    two codes carries CODE?; the same code carries none."""
    new = plays('9_42s', 40, 1, frames=lambda a, k: 1180 + a)
    old = plays('9_42s', 40, 1, frames=lambda a, k: 1370 + a)
    a = records.load(write_read(tmp_path / 'new', 'ganon', new, code='v2.0.6.0-3-g1111111'), 'gen7')
    b = records.load(write_read(tmp_path / 'old', 'ganon', old, code='v2.0.5.0-9-g2222222'), 'gen5')
    same = records.load(write_read(tmp_path / 'same', 'ganon', old, code='v2.0.6.0-3-g1111111'), 'r1')
    found = tables.table(a, [b, same], doors={}, repo=tmp_path)
    assert found['rows'][0]['flags'] == ['gen5: CODE? p50 -190, p90 -190']       # a gain, and still a question
    text = tables.markdown(found)
    assert 'code v2.0.6.0-3-g1111111' in text and 'code v2.0.5.0-9-g2222222' in text
    assert "may be the code's" in text
    assert [c['codes'] for c in found['columns']] == [['v2.0.6.0-3-g1111111'], ['v2.0.5.0-9-g2222222'],
                                                      ['v2.0.6.0-3-g1111111']]
    assert tables.commit_of('v2.0.4.0-213-g6d8a23b0') == '6d8a23b0' and tables.commit_of('unknown') is None
    assert tables.engine_changes('v1-1-g1111111', 'v1-9-g1111111') == []         # one commit: nothing differs
    assert tables.engine_changes('v1-1-g1111111-dirty', 'v1-1-g1111111') is None


def test_the_games_own_visits_are_a_column_of_the_arrivals_played(tmp_path):
    new = plays('3_59n', 3, 2, frames=lambda a, k: 300)
    read = records.load(write_read(tmp_path / 'new', 'darknut', new, each=2), 'new')
    games = tmp_path / 'games.json'
    games.write_text(json.dumps({'kind': records.GAMES_KIND, 'model': '2.0.5.0', 'played': {'code': 'v2-g3333333'},
                                 'visits': {'0:7': [320, 'exit-correct', 1], '1:7': [340, 'death', 4],
                                            '9:9': [1, 'exit-correct', 0]}}))
    column, notes = records.load_column(f'games=games:{games}', read)
    assert column.kind == 'games' and len(column.rows) == 2                 # one visit an arrival, not one a run
    assert notes == ['games: 1 of the arrivals played have no visit of the games on record']
    found = tables.table(read, [column], doors={})
    cell = found['rows'][0]['cells']['games']
    assert (cell['runs'], cell['won'], cell['deaths'], cell['p50'], cell['hits']) == (2, 1, 1, 320, 2.5)
    assert 'the games as they were played' in tables.markdown(found)
    with pytest.raises(records.ReadError, match='not a games file'):
        (tmp_path / 'x.json').write_text('{}')
        records.load_games(tmp_path / 'x.json')


# ------------------------------------------------------------------------------------------------ the order

def _rows(tmp_path, name, episodes, each=1):
    return records.load(write_read(tmp_path / name, 'darknut', episodes, each=each), name).rows


def test_the_order_is_wins_and_deaths_then_time_then_the_rest(tmp_path):
    """The lead's first rule for darknut c1 was on deaths alone and left out speed (Dec 22).  Wins and deaths decide
    where they are clear; within noise the summed p50 does; then hits.  A faster side that clearly wins less loses."""
    base = _rows(tmp_path, 'base', plays('3_59n', 60, 2, frames=lambda a, k: 900 + a, hits=1))
    faster = _rows(tmp_path, 'faster', plays('3_59n', 60, 2, frames=lambda a, k: 800 + a, hits=1))
    dying = _rows(tmp_path, 'dying', plays('3_59n', 60, 2, frames=lambda a, k: 700 + a, wins=lambda a, k: a >= 12))
    one_death = _rows(tmp_path, 'one', plays('3_59n', 60, 2, frames=lambda a, k: 800 + a,
                                             wins=lambda a, k: (a, k) != (0, 0), hits=1))
    hit_less = _rows(tmp_path, 'hits', plays('3_59n', 60, 2, frames=lambda a, k: 900 + a, hits=0))
    found = tables.judge(faster, base)
    assert (found['better'], found['by']) == ('a', 'p50 summed')
    assert [s['measure'] for s in found['steps']] == ['wins', 'deaths', 'p50 summed']    # it stops where it decides
    assert tables.judge(dying, base)['better'] == 'b' and tables.judge(dying, base)['by'] == 'wins'
    assert tables.judge(one_death, base)['by'] == 'p50 summed'      # one death in 120 is noise: time decides
    assert (tables.judge(hit_less, base)['better'], tables.judge(hit_less, base)['by']) == ('a', 'hits a visit')
    assert tables.judge(base, base)['better'] is None
    spoiled = tables.judge(base, base, bombs=((100, 40), (100, 10)))
    assert (spoiled['better'], spoiled['by']) == ('b', 'weapon bombs spoiled')


def test_the_pick_of_several_drops_the_clearly_worse_and_names_what_the_noise_cannot_tell_apart(tmp_path):
    cands = {
        'it100': _rows(tmp_path, 'it100', plays('3_59n', 60, 2, frames=lambda a, k: 700 + a,
                                                wins=lambda a, k: a >= 12)),         # fastest, and dies
        'it200': _rows(tmp_path, 'it200', plays('3_59n', 60, 2, frames=lambda a, k: 900 + a)),
        'it300': _rows(tmp_path, 'it300', plays('3_59n', 60, 2, frames=lambda a, k: 800 + a)),
        'final': _rows(tmp_path, 'final', plays('3_59n', 60, 2, frames=lambda a, k: 800 + a + (a == 0))),
    }
    found = tables.rank(cands)
    assert found['pick'] == 'it300' and found['level'] == ['final']
    assert set(found['out']) == {'it100', 'it200'}
    assert 'wins' in found['out']['it100'] and 'p50 summed' in found['out']['it200']


# ------------------------------------------------------------------------------------------------ 2.0.6.0's reads

needs_s1run206 = pytest.mark.skipif(not (S1RUN206 / 'arrive').is_dir(), reason="2.0.6.0's stored reads are not here")


@needs_s1run206
def test_the_rooms_late_sweep_of_2060_gives_its_settled_numbers():
    """gen7-rooms/r1's late sweep (the ledger, Dec 21): it1274 won 14,396 of 14,400 with 4 deaths, p50 summed
    11,099, from the old folders as they are (no ``read.json``, grouped by door without ``visits.pkl``)."""
    read = records.load(S1RUN206 / 'arrive/sweep-rooms-late/it001274', 'it001274')
    total = tables.total(read.rows)
    assert (total['won'], total['runs'], total['deaths'], total['doors']) == (14396, 14400, 4, 24)
    assert total['p50_sum'] == 11099.0
    assert read.facts[0]['teacher'] == 'gen7-rooms/r1@it1274' and read.facts[0]['episodes_per_state'] == 2
    assert read.codes() == ['v2.0.4.0-213-g6d8a23b0']


@needs_s1run206
def test_darknut_c1_against_it1710_on_seeds_80000_gives_its_settled_numbers():
    """gen7-darknut/c1 final against r2-it1710 (Dec 22, seeds 80000, every door but 5x05, 3 an arrival): 99.81% and
    99.72% of 14,400, that is 14,372 and 14,360 won, 17 and 24 deaths, p50 summed 7,581.5 and 7,687.  The ledger's
    row said 99.73%, 14,361 and 7,689: the mean of the sixteen door rates each rounded to a tenth, and the sum of
    rounded door medians (the lead's reconciliation, Dec 22)."""
    a = records.load(S1RUN206 / 'arrive/dk-final-cmp/c1-final', 'c1')
    b = records.load(S1RUN206 / 'arrive/dk-final-cmp/r2-it1710', 'it1710')
    found = tables.table(a, [b], doors={})
    c1, it1710 = found['totals']['c1'], found['totals']['it1710']
    assert (c1['won'], c1['runs'], c1['deaths'], c1['p50_sum']) == (14372, 14400, 17, 7581.5)
    assert (it1710['won'], it1710['runs'], it1710['deaths'], it1710['p50_sum']) == (14360, 14400, 24, 7687.0)
    assert (f"{c1['rate']:.2%}", f"{it1710['rate']:.2%}") == ('99.81%', '99.72%')
    assert a.seeds() == b.seeds() and min(a.seeds()) == 80000
    against = found['against']['it1710']
    assert against['wins']['paired'] and against['wins']['z'] == pytest.approx(1.46, abs=0.01)
    assert against['p50']['diff'] == -105.5
    rounded = [round(100 * row['cells']['it1710']['rate'], 1) for row in found['rows']]
    assert round(sum(rounded) / 16, 2) == 99.73 and round(sum(rounded) / 1600 * 14400) == 14361    # the old figure
    assert sum(round(row['cells']['it1710']['p50']) for row in found['rows']) == 7689
    assert tables.judge(a.rows, b.rows)['by'] == 'p50 summed' and tables.judge(a.rows, b.rows)['better'] == 'a'
    assert all(not flag.endswith('CODE?') for row in found['rows'] for flag in row['flags'])    # one code

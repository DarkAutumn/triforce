"""Judging a teacher (``triforce.lab.teacher``, docs/lab.md "Judging a teacher") on small synthetic records: every
episode of an arrival counts; a total is the exact sum of its doors; a difference is paired by arrival and carries its
standard error; every column names its code and a time gap between two codes is flagged; the order is wins and deaths,
then time, then the rest; and 2.0.6.0's stored reads give its settled numbers again (where that folder is)."""

import json
import math
from pathlib import Path

import pytest

from triforce.lab import teacher_check as tc
from triforce.lab.teacher import __main__ as cli
from triforce.lab.teacher import gamebombs, launch, ledger, play, reads, records, slots, stats, sweep, tables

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


def test_a_reference_is_read_at_the_doors_the_candidate_played(tmp_path):
    """The previous generation's teachers are one reference of every door (``reads/g5/*``): beside one teacher its
    column, its total and its head are the doors that teacher played, and the runs that played them."""
    new = records.load(write_read(tmp_path / 'new', 'darknut', plays('3_59n', 10, 1, lambda a, k: 300)), 'new')
    write_read(tmp_path / 'g5' / 'darknut', 'darknut', plays('3_59n', 10, 1, lambda a, k: 320),
               checkpoint='/s/runs/gen5-darknut/r1/ckpt.pt')
    write_read(tmp_path / 'g5' / 'ganon', 'ganon', plays('9_42s', 10, 1, lambda a, k: 1300),
               checkpoint='/s/runs/gen5-ganon/r1/ckpt.pt')
    old = records.load(f"{tmp_path / 'g5'}/*", 'gen5')
    assert len(old.rows) == 20 and len(old.facts) == 2
    found = tables.table(new, [old], doors={})
    assert found['totals']['gen5']['runs'] == 10 and found['totals']['gen5']['p50_sum'] == 320
    text = tables.markdown(found)
    assert 'gen5-darknut/r1' in text and 'gen5-ganon/r1' not in text and '9x42' not in text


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
    wasted = tables.judge(base, base, bombs=((100, 40), (100, 10)))
    assert wasted['better'] is None                       # a habit decides nothing on one read each (SpoilWhy)
    assert [s['clear'] for s in wasted['steps'] if s['measure'] == 'weapon bombs wasted'] == [False]
    wasted = tables.judge(base, base, bombs=((100, 40), (100, 10)), bomb_spread=0.05)
    assert (wasted['better'], wasted['by']) == ('b', 'weapon bombs wasted')      # beyond twice the runs' spread
    assert tables.judge(base, base, bombs=((100, 40), (100, 10)), bomb_spread=0.2)['better'] is None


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


# ------------------------------------------------------------------------------------------------ the sweep

def _sweep_folder(root: Path, candidates: dict, each: int = 2, seed: int = 3000, code: str = 'v2-1-gaaaaaaa') -> Path:
    for label, episodes in candidates.items():
        write_read(root / label, 'darknut', episodes, each=each, seed=seed, code=code,
                   checkpoint=f'/store/runs/gen9-darknut/r1/checkpoints/{label}/ckpt.pt')
    return root


def test_a_sweep_counts_every_episode_and_picks_in_the_order(tmp_path):
    """Two runs an arrival: the totals are over all of them (2.0.6.0's sweep summary judged "3 an arrival" on 1)."""
    folder = _sweep_folder(tmp_path / 'sweep', {
        'it000100': plays('3_59n', 50, 2, frames=lambda a, k: 900 + a, wins=lambda a, k: not (a < 12 and k == 1)),
        'it000200': plays('3_59n', 50, 2, frames=lambda a, k: 800 + a),
        'final': plays('3_59n', 50, 2, frames=lambda a, k: 870 + a)})
    candidates = sweep.load(folder)
    assert list(candidates) == ['final', 'it000100', 'it000200']
    found = sweep.sweep(candidates, doors={})
    assert found['totals']['it000100']['runs'] == 100 and found['totals']['it000100']['won'] == 88
    assert found['pick']['pick'] == 'it000200'
    assert 'wins' in found['pick']['out']['it000100'] and 'p50 summed' in found['pick']['out']['final']
    text = sweep.markdown(found)
    assert '88/100 (88.0%)' in text and '**The pick: it000200**' in text and 'confirm it on fresh seeds' in text
    assert 'gen9-darknut/r1@it200' in text and 'code v2-1-gaaaaaaa' in text      # which run, on which code


def test_a_confirmation_on_the_seeds_that_chose_is_refused(tmp_path):
    chosen = sweep.load(_sweep_folder(tmp_path / 'sweep', {
        'it000200': plays('3_59n', 30, 2, frames=lambda a, k: 800 + a),
        'final': plays('3_59n', 30, 2, frames=lambda a, k: 870 + a)}))
    again = sweep.load(_sweep_folder(tmp_path / 'again', {
        'it000200': plays('3_59n', 30, 2, frames=lambda a, k: 800 + a, seed=3050),
        'final': plays('3_59n', 30, 2, frames=lambda a, k: 870 + a, seed=3050)}, seed=3050))
    with pytest.raises(sweep.SweepError, match='seeds 3050-3059.*played no part in choosing'):
        sweep.confirm('it000200', again, chosen)
    fresh = sweep.load(_sweep_folder(tmp_path / 'fresh', {
        'it000200': plays('3_59n', 30, 2, frames=lambda a, k: 805 + a, seed=50000),
        'final': plays('3_59n', 30, 2, frames=lambda a, k: 872 + a, seed=50000)}, seed=50000))
    found = sweep.confirm('it000200', fresh, chosen)
    assert found['verdict'] == 'CONFIRMED' and found['against']['final']['standing'] == 'ahead'
    assert found['totals']['it000200']['p50_sum'] == 819.5                  # the fresh numbers are the ones quoted
    assert '**it000200: CONFIRMED**' in sweep.confirm_markdown(found)
    with pytest.raises(sweep.SweepError, match='at least one other'):
        sweep.confirm('it000200', {'it000200': fresh['it000200']})


def test_a_pick_that_was_luck_is_not_confirmed(tmp_path):
    """On the sweep's episodes it200 led; on fresh seeds the final is clearly faster: the margin was the episodes'."""
    fresh = sweep.load(_sweep_folder(tmp_path / 'fresh', {
        'it000200': plays('3_59n', 30, 2, frames=lambda a, k: 880 + a, seed=50000),
        'it000300': plays('3_59n', 30, 2, frames=lambda a, k: 880 + a + (a == 3), seed=50000),
        'final': plays('3_59n', 30, 2, frames=lambda a, k: 800 + a, seed=50000)}, seed=50000))
    found = sweep.confirm('it000200', fresh)
    assert found['verdict'] == 'NOT CONFIRMED'
    assert found['against']['final']['standing'] == 'behind' and found['against']['final']['by'] == 'p50 summed'
    assert found['against']['it000300']['standing'] == 'level'
    assert 'did not hold on other seeds' in sweep.confirm_markdown(found)


def test_a_runs_checkpoints_for_a_sweep(tmp_path):
    run = tmp_path / 'r1'
    for iteration in (100, 200, 300):
        (run / 'checkpoints' / f'it{iteration:06d}').mkdir(parents=True)
        (run / 'checkpoints' / f'it{iteration:06d}' / 'ckpt.pt').write_bytes(b'x')
    (run / 'ckpt.pt').write_bytes(b'x')
    assert [label for label, _ in sweep.checkpoints(run, last=2)] == ['it000200', 'it000300', 'final']
    assert [label for label, _ in sweep.checkpoints(run, iterations=[100], final=False)] == ['it000100']
    assert len(sweep.checkpoints(run)) == 4
    with pytest.raises(sweep.SweepError, match='no checkpoint of it150'):
        sweep.checkpoints(run, iterations=[150])


# ------------------------------------------------------------------------------------------------ the reads

def test_wait_is_counted_in_frames_not_decisions(tmp_path):
    """Waiting, Dec 21: a one-frame wait for a Leever to surface read like idling when every WAIT counted alike.
    Ten one-frame WAITs are ten frames of a 400-frame visit; four 16-frame WAITs are 68."""
    timing = ''.join([_joint(1, 0, 0)] * 10 + [_joint(0, 3, 3)] * 10)          # ten WAIT 0, ten MOVE E 32
    idling = ''.join([_joint(1, 0, 3)] * 4 + [_joint(0, 3, 3)] * 16)           # four WAIT 16
    assert tc.wait_frames(timing) == 10 and tc.wait_frames(idling) == 68
    assert tc.wait_frames('') == 0 and tc.wait_frames('ff' + _joint(0, 1, 2)) == 0
    assert tc.decode(timing)[1] == 10 and tc.decode(idling)[1] == 4            # by decisions the timing one "waits" more
    base = records.load(write_read(tmp_path / 'base', 'ow-leever',
                                   plays('0_0be', 30, 1, frames=lambda a, k: 400, actions=_joint(0, 3, 3) * 20)), 'old')
    timed = records.load(write_read(tmp_path / 'timed', 'ow-leever',
                                    plays('0_0be', 30, 1, frames=lambda a, k: 400, actions=timing)), 'new')
    idle = records.load(write_read(tmp_path / 'idle', 'ow-leever',
                                   plays('0_0be', 30, 1, frames=lambda a, k: 400, actions=idling)), 'new')
    found = reads.waits(timed, [base], doors={})
    cell = found['rows'][0]['cells']['new']
    assert (cell['frames'], cell['decisions']) == (10, 10) and cell['share'] == pytest.approx(0.025)
    assert found['rows'][0]['flags'] == []                                      # half its decisions, 2.5% of its frames
    found = reads.waits(idle, [base], doors={})
    assert found['rows'][0]['cells']['new']['share'] == pytest.approx(0.17)
    assert found['rows'][0]['flags'] == ['old: WAIT 0.17 of the frames against 0.00']
    assert '68.0 frames, 17.0%, 4.00' in reads.waits_table(found)


def _bomb(room='3x59', wall=False, wasted=False, killed_first=False, swings=0, charged=0, nothing=False,
          old=False) -> dict:
    """A scanned bomb; ``old``: as 2.0.6.0's scans wrote it (``spoiled`` alone: both joined)."""
    bomb = {'room': room, 'wall': wall, 'spoiled': wasted or killed_first, 'killed_first': killed_first,
            'wasted': wasted, 'swing': swings > 0, 'swings': swings, 'charged': charged, 'predicted': 1,
            'landed': 0 if wasted or killed_first else 1, 'nothing': nothing}
    if old:
        del bomb['killed_first'], bomb['wasted']
    return bomb


def test_a_bomb_is_wasted_or_its_target_was_killed_first_never_both():
    """SpoilWhy, Dec 22: the tables' "spoiled" joined a target the sword killed first (the kill was made: the reward
    charges nothing) and a bomb the swing made miss (the waste).  117 of gen7-walkers/r1's 278 were the first."""
    assert reads.bomb_fate({'killed first': 1}) == (True, False)
    assert reads.bomb_fate({'split': 1}) == (False, True)                  # a Vire or a Zol split under the sword
    assert reads.bomb_fate({'flash': 1}) == (False, True) and reads.bomb_fate({'shoved': 2}) == (False, True)
    assert reads.bomb_fate({'killed first': 1, 'shoved': 1}) == (False, True)   # one target each way: the waste counts
    assert reads.bomb_fate({}) == (False, False)
    # Which of the two is told by the first touch of the sword on the target after the bomb was laid.  The frames'
    # own order ("killed before the blast" first) filed a target that was hit, flashed and was then killed by a
    # later swing under "killed first", and the reward charges that swing as a spoil (63 of r1's 176 such bombs).
    assert reads.first_touch('killed first', (True, False)) == 'killed first'        # the first touch killed it
    assert reads.first_touch('killed first', (False, False)) == 'hit, killed later'  # the waste
    assert reads.first_touch('killed first', (True, True)) == 'split' and reads.first_touch('split', None) == 'split'
    assert reads.first_touch('flash', (False, False)) == 'flash' and reads.first_touch('shoved', None) == 'shoved'
    assert reads.bomb_fate({'hit, killed later': 1}) == (False, True)
    assert reads.bomb_fate({'killed first': 2, 'hit, killed later': 1}) == (False, True)


def test_the_bomb_read_splits_wall_and_weapon_bombs_and_rates_them_by_visits(tmp_path):
    bombs = ([_bomb(wasted=True, swings=2, charged=1)] * 3 + [_bomb(killed_first=True, swings=1)] * 2 + [_bomb()] * 5
             + [_bomb('3x5b', wall=True, wasted=True, swings=1)] + [_bomb('3x5b', wall=True)] * 3
             + [_bomb('8x4e', wasted=True, nothing=True)])
    counts = reads.bomb_counts(bombs)
    weapon = counts[('3x59', 'weapon')]
    assert (weapon['bombs'], weapon['spoiled'], weapon['wasted'], weapon['killed_first']) == (10, 5, 3, 2)
    assert (weapon['swing'], weapon['swings'], weapon['charged']) == (5, 8, 3)
    assert (weapon['with_charged'], weapon['wasted_with_charged']) == (3, 3)
    assert (weapon['without_charged'], weapon.get('wasted_without_charged', 0)) == (7, 0)
    assert counts[('all', 'wall')]['bombs'] == 4 and counts[('all', 'weapon')]['bombs'] == 11
    assert reads.weapon_totals(bombs) == (11, 4)        # wasted weapon bombs: not the kills-first, not the wall bomb
    rows = records.load(write_read(tmp_path / 'r', 'darknut', plays('3_59n', 20, 1, frames=lambda a, k: 300)
                                   + plays('8_4es', 500, 1, frames=lambda a, k: 300, seed=9000, room=(8, 0x4e))),
                        'r').rows
    text = reads.bomb_tables({'new': {'bombs': bombs, 'rows': rows}})
    assert 'new: bombs, target killed first, wasted, a swing in the fuse, hurt nothing' in text
    assert '| 3x59 | weapon | 10, 2 (20%), 3 (30%), 50%, 0% |' in text
    assert '| 3x5b | wall | 4, 0 (0%), 1 (25%), 25%, 0% |' in text
    assert '| 3x59 | 10, 5, 8, 3 of 8 (38%), 3 of 3 (100%), 0 of 7 (0%) |' in text
    assert '| 3x59 | 20, 10, 500, 3 (30%) |' in text                # ten bombs in 20 visits: 500 a 1,000
    assert '| 8x4e | 500, 1, 2, 1 (100%) |' in text                 # "100% wasted" of one bomb in 500 visits
    assert '| all | 520, 11, 21, 4 (36%) |' in text
    assert 'read by read' not in text                               # one column: nothing is compared
    # a scan from before Dec 22 has `spoiled` alone: shown as both, and said so
    old = [_bomb(wasted=True, old=True)] * 2 + [_bomb(killed_first=True, old=True)] + [_bomb(old=True)] * 7
    text = reads.bomb_tables({'new': {'bombs': bombs, 'rows': rows}, 'gen5': {'bombs': old, 'rows': None}})
    assert '10, 2 (20%), 3 (30%), 50%, 0% | 10, ?, 3 (30%)\\*, 0%, 0% |' in text
    assert 'not told apart' in text and not reads.told_apart(old) and reads.told_apart(bombs)


def _reads_of(*shares, laid=400) -> dict:
    return {f'it{i}': {'bombs': [_bomb(wasted=True)] * round(share * laid) + [_bomb()] * (laid - round(share * laid))}
            for i, share in enumerate(shares)}


def test_a_habit_is_no_effect_until_the_runs_reads_stand_apart():
    """SpoilWhy, Dec 22: walkers r1 wasted 19% of its weapon bombs and r2 25% on one read each, and r1's own late
    checkpoints read 12.8%, 22.5% and 21.2% on the same seeds.  A difference between runs is an effect only where
    each run is read three times (checkpoints; two where the reads are training seeds) and every read of one lies
    beyond every read of the other; the checkpoint-to-checkpoint spread stands beside every comparison."""
    one_each = {'r1': _reads_of(0.19)['it0'], 'r2': _reads_of(0.25)['it0']}
    found = reads.habit(one_each)
    assert not found['pairs'][0]['effect'] and 'r1 has 1 read(s), r2 1' in found['pairs'][0]['why']
    assert found['pairs'][0]['diff'] == pytest.approx(0.06)
    walkers = {**{f'r1:{k}': v for k, v in _reads_of(0.128, 0.225, 0.212).items()},
               **{f'r2:{k}': v for k, v in _reads_of(0.278, 0.243, 0.26).items()}}
    found = reads.habit(walkers)
    assert (found['runs']['r1']['low'], found['runs']['r1']['high']) == (pytest.approx(0.1275), pytest.approx(0.225))
    assert not found['pairs'][0]['effect'] and 'inside the checkpoint-to-checkpoint spread' in found['pairs'][0]['why']
    apart = {**{f'r1:{k}': v for k, v in _reads_of(0.10, 0.12, 0.11).items()},
             **{f'r2:{k}': v for k, v in _reads_of(0.30, 0.33, 0.31).items()}}
    found = reads.habit(apart)
    assert found['pairs'][0]['effect'] and found['pairs'][0]['diff'] == pytest.approx(0.2033, abs=1e-3)
    two = {key: value for key, value in apart.items() if not key.endswith('it2')}
    assert not reads.habit(two)['pairs'][0]['effect'] and reads.habit(two, min_reads=2)['pairs'][0]['effect']
    text = reads.bomb_tables(walkers)
    assert '- r1: it0 12.8% ± 1.7% of 400, it1 22.5% ± 2.1% of 400, it2 21.2% ± 2.0% of 400; spread 12.8% to 22.5% ' \
           '(9.8 points)' in text
    assert '- r2 against r1: +7.2 points; **not shown to be an effect**' in text
    assert '**an effect**: every read of one run lies beyond every read of the other' in reads.bomb_tables(apart)
    by_replay = {'a': [_bomb(wasted=True)] * 4, 'b': [_bomb()] * 4, 'c': [_bomb(wasted=True)] * 4, 'd': [_bomb()] * 4}
    clustered = reads.waste_share({'bombs': [b for bombs in by_replay.values() for b in bombs], 'by_replay': by_replay})
    assert clustered['share'] == 0.5 and clustered['se'] > math.sqrt(0.25 / 16)     # a visit's bombs go together


def test_the_drops_read_counts_winning_visits_by_room(tmp_path):
    episodes = (plays('7_1cw', 10, 1, frames=lambda a, k: 300, hearts=(2, 1), fairies=(1, 1), health=(4.0, 5.0),
                      room=(7, 0x1c))
                + plays('7_1cw', 5, 1, frames=lambda a, k: 300, wins=lambda a, k: False, hearts=(2, 0), seed=3500,
                        room=(7, 0x1c))[:0])
    lost = [record(state('7_1cw', 90 + i), 3900 + i, 300, ending='death', hearts=(3, 0), room=(7, 0x1c))
            for i in range(4)]
    rows = records.load(write_read(tmp_path / 'r', 'boss-digdogger', episodes + lost), 'new').rows
    found = reads.drops(rows)
    assert found == {'7x1c': {'visits': 10, 'hearts_dropped': 20, 'hearts_taken': 10, 'fairies_dropped': 10,
                              'fairies_taken': 10, 'bombs_dropped': 0, 'bombs_taken': 0, 'entry': 40.0, 'exit': 50.0}}
    text = reads.drops_table({'new': rows})
    assert '| 7x1c | new | 10 | 20 | 10 (50%) | 10 | 10 (100%) | 0 | - | 4.00 | 5.00 |' in text
    assert reads.drops(rows, ['9x99']) == {}


# ------------------------------------------------------------------------------------------------ the slots

ROOMS = {'3_4bs': (3, 0x4b), '3_7be': (3, 0x7b), '5_66w': (5, 0x66)}


def _walkers(tmp_path, name: str, gibdo: int, zol_7b: int, stall: bool, seed: int, run: str) -> records.Read:
    """A walkers run from the same arrivals: gibdo's 5x66 W and zol's 3x7b E at the given frames, zol's 3x4b S
    stalling (15 of 100 runs lost) or not; two runs an arrival, a few frames apart."""
    frames = lambda base: (lambda a, k: base + a % 7 + 3 * k)      # noqa: E731
    folder = tmp_path / name
    write_read(folder, 'gibdo', plays('5_66w', 50, 2, frames(gibdo), seed=seed, room=ROOMS['5_66w']), each=2,
               seed=seed, checkpoint=f'/store/runs/gen9-walkers/{run}/ckpt.pt')
    write_read(folder, 'zol', plays('3_7be', 50, 2, frames(zol_7b), seed=seed, room=ROOMS['3_7be'])
               + plays('3_4bs', 50, 2, frames(640), wins=lambda a, k: not (stall and a < 15 and k == 0),
                       seed=seed + 100, room=ROOMS['3_4bs']), each=2, seed=seed,
               checkpoint=f'/store/runs/gen9-walkers/{run}/ckpt.pt')
    return records.load(folder, name)


def test_slots_go_by_family_then_by_room_only_where_clear(tmp_path):
    """Two runs of walkers (2.0.6.0's r1 and r2): r1 stalls at zol's 3x4b S and is faster at gibdo's 5x66 and zol's
    3x7b.  The best single run is r2 (wins first); gibdo goes to r1 (clearly faster), zol stays r2 (r1 loses there),
    and of zol's rooms 3x7b goes to r1.  Nothing moves on a gap inside the seed-to-seed spread."""
    r1 = _walkers(tmp_path, 'r1', gibdo=800, zol_7b=250, stall=True, seed=90000, run='r1/checkpoints/it002166')
    r2 = _walkers(tmp_path, 'r2', gibdo=900, zol_7b=300, stall=False, seed=90000, run='r2')
    candidates = {'r1': r1, 'r2': r2}
    choice = slots.choose(candidates)
    assert choice['single'] == 'r2' and 'wins' in choice['rank']['out']['r1']
    assert choice['families']['gibdo']['run'] == 'r1' and choice['families']['gibdo']['by'] == 'p50 summed'
    assert choice['families']['zol']['run'] == 'r2'
    assert list(choice['rooms']) == [('zol', '3x7b')] and choice['rooms'][('zol', '3x7b')]['run'] == 'r1'
    assert choice['spread']['5_66w']['blocks'] == 2 and choice['spread']['5_66w']['sd'] > 0
    assert slots.slots(choice, candidates) == ['+gibdo@d3first=gen9-walkers/r1-it002166',
                                               '+zol@d3first=gen9-walkers/r2',
                                               "'+zol@d3first[3x7b]=gen9-walkers/r1-it002166'"]
    level = {'r1': _walkers(tmp_path, 'l1', gibdo=900, zol_7b=301, stall=False, seed=90000, run='r1'), 'r2': r2}
    quiet = slots.choose(level)
    assert {found['run'] for found in quiet['families'].values()} == {quiet['single']} and quiet['rooms'] == {}
    assert 'Not confirmed yet' in slots.markdown(choice, candidates)


def test_the_mix_is_confirmed_on_a_second_block_of_seeds_against_the_best_single_run(tmp_path):
    r1 = _walkers(tmp_path, 'r1', gibdo=800, zol_7b=250, stall=True, seed=90000, run='r1')
    r2 = _walkers(tmp_path, 'r2', gibdo=900, zol_7b=300, stall=False, seed=90000, run='r2')
    candidates = {'r1': r1, 'r2': r2}
    choice = slots.choose(candidates)
    with pytest.raises(sweep.SweepError, match='played no part in choosing'):
        slots.confirm(choice, candidates, candidates)                  # the same seeds are no second block
    fresh = {'r1': _walkers(tmp_path, 'f1', gibdo=805, zol_7b=252, stall=True, seed=110000, run='r1'),
             'r2': _walkers(tmp_path, 'f2', gibdo=898, zol_7b=301, stall=False, seed=110000, run='r2')}
    found = slots.confirm(choice, fresh, candidates)
    assert found['verdict'] == 'MIX' and found['reverted'] == {}
    assert found['mix']['won'] == found['single']['won'] == 300 and found['mix']['p50_sum'] < found['single']['p50_sum']
    text = slots.markdown(choice, candidates, found)
    assert 'ship the MIX' in text and "'+zol@d3first[3x7b]=gen9-walkers/r1'" in text
    # r1's gibdo speed does not repeat, its 3x7b does: gibdo goes back to r2, the room slot stays
    partly = {'r1': _walkers(tmp_path, 'p1', gibdo=900, zol_7b=252, stall=True, seed=110000, run='r1'),
              'r2': fresh['r2']}
    found = slots.confirm(choice, partly, candidates)
    assert list(found['reverted']) == ['gibdo'] and found['choice']['families']['gibdo']['run'] == 'r2'
    assert found['verdict'] == 'MIX' and list(found['choice']['rooms']) == [('zol', '3x7b')]
    # nothing repeats: ship the single
    nothing = {'r1': _walkers(tmp_path, 'n1', gibdo=900, zol_7b=301, stall=True, seed=110000, run='r1'),
               'r2': fresh['r2']}
    found = slots.confirm(choice, nothing, candidates)
    assert found['verdict'] == 'SINGLE' and set(found['reverted']) == {'gibdo', 'zol[3x7b]'}
    text = slots.markdown(choice, candidates, found)
    assert 'ship the SINGLE' in text and 'r1' not in text.split('```')[1]
    assert slots.sealed('gen7-walkers/r1@it2166') == 'gen7-walkers/r1-it002166'


# ------------------------------------------------------------------------------------------------ the launch plan

def _queue_row(group: str, parallel: int, megabytes: float, extra=()) -> dict:
    return {'speed': {'gpu_peak_mb': megabytes},
            'command': ['.venv/bin/python', '-m', 'triforce.lab.train', '--name', f'gen7-{group}', '--group', group,
                        '--parallel', str(parallel), *extra]}


PEAKS = [_queue_row('walkers', 18, 9590.0), _queue_row('walkers', 18, 9566.0), _queue_row('darknut', 20, 8244.0),
         _queue_row('rooms', 8, 3016.0), _queue_row('boss-gohma', 8, 2070.0),
         {'speed': {'gpu_peak_mb': 7398.0}, 'command': ['triforce', 'train', '--parallel', '20']},     # not a teacher
         {'speed': {}, 'command': ['.venv/bin/python', '-m', 'triforce.lab.train', '--group', 'ganon']}]


def _plan(tmp_path, teachers=None) -> dict:
    text = {
        'agent': 'Stage1Run207', 'task': '2.0.7.0', 'worktree': str(tmp_path / 'gen80'), 'harvest': '261219-gen7h',
        'prefix': 'gen8', 'train': ['--data', 'harvested=261219-gen7h', '--seed', '4101'],
        'reads': {'episodes': 1, 'seed': 3000, 'refs': {'gen7': 'reads/g7/*/', 'games': 'games:ref/games.json'},
                  'sweep': {'last': 4, 'episodes': 2}},
        'teachers': teachers or [
            {'group': 'rooms', 'run': 'r1', 'train': ['--parallel', '8']},
            {'group': 'walkers', 'run': 'r1', 'train': ['--parallel', '18'], 'item': 229,
             'exit': {'base': 'gen7-walkers/r2', 'base_code': '~/git/triforce-gen70'}},
            {'group': 'darknut', 'run': 'r1', 'train': ['--parallel', '20']},
            {'group': 'boss-gohma', 'run': 'r1', 'train': ['--parallel', '8']},
            {'group': 'darknut-5x05', 'run': 'c1', 'continues': 'darknut', 'train': ['--parallel', '20']},
            {'group': 'patra', 'run': 'r1', 'train': ['--parallel', '12']}]}
    path = tmp_path / 'plan.yaml'
    path.write_text(json.dumps(text))                          # JSON is YAML
    return launch.load(path)


def test_lanes_go_by_the_gpu_memory_the_queue_recorded(tmp_path):
    peaks = launch.peaks_of(PEAKS)
    assert peaks == {'groups': {'walkers': pytest.approx(9590 / 1024), 'darknut': pytest.approx(8244 / 1024),
                                'rooms': pytest.approx(3016 / 1024), 'boss-gohma': pytest.approx(2070 / 1024)},
                     'games': {18: pytest.approx(9590 / 1024), 20: pytest.approx(8244 / 1024),
                               8: pytest.approx(3016 / 1024)}}
    found = launch.lanes(_plan(tmp_path), peaks)
    assert [t['group'] for t in found['heavy']] == ['walkers', 'darknut', 'darknut-5x05', 'patra']
    assert [t['group'] for t in found['light']] == ['rooms', 'boss-gohma']
    assert found['memory']['darknut-5x05'][1] == 'the peak of trainings with 20 games'      # not its group's 8-game run
    assert found['memory']['patra'] == (None, 'no record of the group or of its games: taken as heavy (give gpu_gb)')


def test_every_read_is_chained_behind_its_training_and_a_room_teacher_is_fired_by_its_groups_run(tmp_path):
    config = _plan(tmp_path)
    found = launch.plan(config, launch.peaks_of(PEAKS))
    jobs = {job.key: job for job in found['jobs']}
    # the heavy lane one after another, the light lane beside it; a failed training does not hold its lane
    assert (jobs['train:walkers'].after, jobs['train:darknut'].after, jobs['train:patra'].after) == (
        [], ['train:walkers'], ['train:darknut'])
    assert (jobs['train:rooms'].after, jobs['train:boss-gohma'].after) == ([], ['train:rooms'])
    assert not any(job.after_ok for job in found['jobs'] if job.kind == 'train')
    # every read behind its training, the bomb read behind the play
    for group in ('walkers', 'darknut', 'rooms', 'boss-gohma', 'patra'):
        for kind in ('read', 'sweep'):
            assert (jobs[f'{kind}:{group}'].after, jobs[f'{kind}:{group}'].after_ok) == ([f'train:{group}'], True)
        assert (jobs[f'bombs:{group}'].after, jobs[f'bombs:{group}'].after_ok) == ([f'read:{group}'], True)
    assert jobs['exit:walkers'].after == ['train:walkers'] and 'exit:darknut' not in jobs
    assert '--base-code' in jobs['exit:walkers'].command
    # the room teacher: no training yet (its --load names a run that does not exist), a fire job behind its group's
    assert 'train:darknut-5x05' not in jobs and not any('--load' in job.command for job in found['jobs'])
    fire = jobs['fire:darknut-5x05']
    assert (fire.after, fire.after_ok, fire.express) == (['train:darknut'], True, True)
    assert fire.command[-5:] == ['launch', config['plan'], '--only', 'darknut-5x05', '--run']
    assert found['jobs'][-1] is fire                             # after every training it could name
    assert all(len(job.desc) <= 120 for job in found['jobs'])
    script = launch.commands(config, found)
    assert '# HEAVY lane, one after another: walkers (9.4 GB' in script and 'patra (? GB' in script
    assert '--after $TRAIN_WALKERS --after-ok' in script and '--after $READ_WALKERS --after-ok' in script
    assert 'TRAIN_DARKNUT=$(' in script and '--after $TRAIN_WALKERS --timeout' not in script
    assert "--ref 'gen7=" + str(tmp_path / 'gen80/target/s1run/reads/g7') + "/*'" in script     # quoted: a glob
    assert '--item 229' in script and script.count('--item') == 5       # walkers' five jobs
    # the fire job's call: the continuation at the end of its lane, loading its group's run, with its own reads
    fired = launch.plan(config, launch.peaks_of(PEAKS), 'darknut-5x05', {'heavy': '9805', 'light': '9700'})
    train = fired['jobs'][0]
    assert train.key == 'train:darknut-5x05' and train.after == ['9805']
    assert train.command[train.command.index('--load') + 1] == 'gen8-darknut/r1'
    assert [job.kind for job in fired['jobs']] == ['train', 'read', 'bombs', 'sweep']
    assert '--after 9805 ' in launch.commands(config, fired)


def test_running_the_plan_queues_each_job_behind_the_ids_before_it_and_records_them(tmp_path):
    config = _plan(tmp_path, [{'group': 'darknut', 'run': 'r1', 'train': ['--parallel', '20']},
                              {'group': 'rooms', 'run': 'r1', 'train': ['--parallel', '8']},
                              {'group': 'darknut-5x05', 'run': 'c1', 'continues': 'darknut',
                               'train': ['--parallel', '20']}])
    calls = []

    def call(argv, cwd):
        calls.append((argv, cwd))
        return str(9800 + len(calls))
    queued = launch.run(config, launch.peaks_of(PEAKS), log=lambda text: None, call=call)
    ids = {job.key: number for job, number in queued}
    assert ids['train:darknut'] == '9801' and all(cwd == config['worktree'] for _, cwd in calls)
    read = next(argv for argv, _ in calls if 'read-gen8-darknut-r1' in argv)
    assert read[read.index('--after') + 1] == '9801' and '--after-ok' in read and '--detach' in read
    bombs = next(argv for argv, _ in calls if 'bombs-gen8-darknut-r1' in argv)
    assert bombs[bombs.index('--after') + 1] == ids['read:darknut']
    fire = next(argv for argv, _ in calls if 'fire-darknut-5x05' in argv)
    assert fire[fire.index('--after') + 1] == '9801' and '--express' in fire
    rows = launch.read_queued(Path(config['out']) / launch.QUEUED)
    assert len(rows) == len(calls) and launch.last_trainings(rows) == {'heavy': '9801', 'light': ids['train:rooms']}
    # the fire job, later: the continuation goes behind the heavy lane's last training on record
    calls.clear()
    queued = launch.run(config, launch.peaks_of(PEAKS), only='darknut-5x05', log=lambda text: None, call=call)
    train = calls[0][0]
    assert train[train.index('--after') + 1] == '9801' and '--after-ok' not in train
    assert train[train.index('--load') + 1] == 'gen8-darknut/r1'
    assert launch.last_trainings(launch.read_queued(Path(config['out']) / launch.QUEUED))['heavy'] == queued[0][1]

    def refuse(argv, cwd):
        raise launch.PlanError('the queue did not take it (exit 2): no run gen8-darknut/r1')
    with pytest.raises(launch.PlanError, match='train:darknut-5x05: .*queued so far: nothing'):
        launch.run(config, launch.peaks_of(PEAKS), only='darknut-5x05', log=lambda text: None, call=refuse)


def test_a_plan_that_cannot_be_laid_out_says_what_to_change(tmp_path):
    with pytest.raises(launch.PlanError, match='continues goriya, which the plan does not train'):
        _plan(tmp_path, [{'group': 'goriya-7x1b', 'run': 'c1', 'continues': 'goriya'}])
    with pytest.raises(launch.PlanError, match='rooms is there twice'):
        _plan(tmp_path, [{'group': 'rooms', 'run': 'r1'}, {'group': 'rooms', 'run': 'r2'}])
    (tmp_path / 'bad.yaml').write_text('agent: A\n')
    with pytest.raises(launch.PlanError, match='`task` is missing'):
        launch.load(tmp_path / 'bad.yaml')


# ------------------------------------------------------------------------------------------------ the ledger, the CLI

def test_a_ledger_row_is_drafted_from_the_numbers(tmp_path):
    new = records.load(write_read(tmp_path / 'new', 'ganon', plays('9_42s', 40, 2, frames=lambda a, k: 1180 + a,
                                                                   wins=lambda a, k: (a, k) != (0, 0), hits=1,
                                                                   hearts=(1, 1), room=(9, 0x42)),
                                  each=2, code='v2.0.6.0-3-g1111111', checkpoint='/s/runs/gen7-ganon/r1/ckpt.pt'), 'gen7')
    old = records.load(write_read(tmp_path / 'old', 'ganon', plays('9_42s', 40, 2, frames=lambda a, k: 1370 + a,
                                                                   hits=2, hearts=(1, 0), room=(9, 0x42)),
                                  each=2, code='v2.0.5.0-9-g2222222'), 'gen5')
    found = tables.table(new, [old], doors={}, repo=tmp_path)
    bombs = {'gen7': {'bombs': [_bomb('9x42', wasted=True)] + [_bomb('9x42', killed_first=True)] + [_bomb('9x42')] * 2,
                      'rows': new.rows},
             'gen5': {'bombs': [_bomb('9x42')] * 2, 'rows': old.rows}}
    row = ledger.row('ganon', 'gen7-ganon/r1', found, bombs=bombs, drops={'gen7': new.rows, 'gen5': old.rows},
                     waits=reads.waits(new, [old], doors={}))
    assert row.startswith('| ganon | **proposed** ') and row.count('|') == 4 and '`gen7-ganon/r1`' in row
    assert '79 of 80 (98.75%), 1 deaths, p50 summed 1,200' in row
    assert 'Against gen5: 80 of 80 (100.00%), 0 deaths, wins -1.25 points' in row
    assert 'p50 summed 1,389.5 (-189.5 ± ' in row
    assert 'Each side on its own code (gen7 v2.0.6.0-3-g1111111; gen5 v2.0.5.0-9-g2222222)' in row
    assert 'CODE?' in row
    assert 'weapon bombs 4, 50 a 1,000 visits, wasted 1 (25%), target killed first 1 (25%)' in row
    assert 'gen5 against gen7 -25.0 points wasted: not shown to be an effect (gen7 has 1 read(s), gen5 1' in row
    assert 'Heart drops taken in winning visits: 9x42 gen7 79 of 79 (100%), gen5 0 of 80 (0%)' in row
    assert 'WAIT, share of the frames: gen7 0.0%, gen5 0.0%' in row
    assert ledger.draft(row).startswith('| Teacher | State | Notes |\n|---|---|---|\n| ganon |')


def test_the_cli_reads_tables_and_refuses_with_a_reason(tmp_path, capsys, monkeypatch):
    new = write_read(tmp_path / 'new', 'darknut', plays('3_59n', 20, 2, frames=lambda a, k: 800 + a), each=2)
    old = write_read(tmp_path / 'old', 'darknut', plays('3_59n', 20, 2, frames=lambda a, k: 900 + a), each=2)
    assert cli.main(['table', str(new), '--ref', f'old={old}', '--json', str(tmp_path / 't.json')]) == 0
    out = capsys.readouterr().out
    assert 'new against old (1 doors, paired by arrival)' in out and '40/40 (100.0%)' in out
    assert json.loads((tmp_path / 't.json').read_text())['totals']['new']['p50_sum'] == 809.5
    assert cli.main(['table', str(tmp_path / 'none')]) == 2
    assert 'no such read folder' in capsys.readouterr().err
    assert cli.main(['slots', f'r1={new}', f'r2={old}']) == 0
    assert '+darknut@d3first=' in capsys.readouterr().out
    folder = _sweep_folder(tmp_path / 'sweep', {'it000200': plays('3_59n', 20, 2, frames=lambda a, k: 800 + a),
                                                'final': plays('3_59n', 20, 2, frames=lambda a, k: 870 + a)})
    assert cli.main(['sweep', '--read', str(folder)]) == 0
    assert '**The pick: it000200**' in capsys.readouterr().out
    for label in ('it000200', 'final'):                     # the sweep's checkpoints must exist to be played again
        monkeypatch.setattr(Path, 'is_file', lambda self, real=Path.is_file: self.name == 'ckpt.pt' or real(self))
    assert cli.main(['confirm', str(folder), '--seed', '3010']) == 2        # inside the sweep's seeds 3000-3039
    assert 'played no part in choosing it' in capsys.readouterr().err
    monkeypatch.undo()
    config = _plan(tmp_path, [{'group': 'rooms', 'run': 'r1', 'train': ['--parallel', '8']}])
    monkeypatch.setattr(launch, 'read_peaks', lambda: launch.peaks_of(PEAKS))
    assert cli.main(['launch', config['plan']]) == 0
    assert 'TRAIN_ROOMS=$(' in capsys.readouterr().out


def test_what_a_run_plays_of_the_arrivals(tmp_path):
    assert play.room_prefix('5x05') == '5_05'
    assert play.doors_wanted(None, None) is None and play.doors_wanted(None, ['3_59']) == ['3_59']
    assert play.doors_wanted(['5_05'], None) == ['5_05']                # a room teacher plays its room
    assert play.doors_wanted(['5_05'], ['5_05e', '3_59']) == ['5_05e'] and play.doors_wanted(['5_05'], ['3_59']) == []
    for name in ('d3first_5_05e_h1_2', 'd3first_5_05c_h1_3', 'd3first_3_59n_h1_4', 'd3first_3_59s_h2_9'):
        (tmp_path / f'{name}.state').write_bytes(b'')
    assert play.arrival_states(tmp_path) == ['d3first_3_59n_h1_4', 'd3first_3_59s_h2_9', 'd3first_5_05c_h1_3',
                                              'd3first_5_05e_h1_2']
    assert play.arrival_states(tmp_path, ['5_05']) == ['d3first_5_05c_h1_3', 'd3first_5_05e_h1_2']
    assert play.arrival_states(tmp_path, None, ['5_05']) == ['d3first_3_59n_h1_4', 'd3first_3_59s_h2_9']
    assert play.arrival_states(tmp_path, []) == []
    names = ['d3first_3_59n_h1_4', 'd3first_3_59n_h2_4', 'd3first_3_59n_h3_4', 'd3first_3_5bw_h1_9']
    assert play.first_of_each_door(names, 2) == ['d3first_3_59n_h1_4', 'd3first_3_59n_h2_4', 'd3first_3_5bw_h1_9']
    assert play.first_of_each_door(names, None) == names


# ------------------------------------------------------------------------------------------------ whole games

ONE_ROOM = sorted((Path(__file__).parent / 'fixtures' / 'spoil_aid').glob('*.tfreplay'))    # teachers' arrival replays


def test_a_one_room_replay_reads_the_same_as_a_game_as_by_the_room_read(tmp_path):
    """``gamebombs.game_bombs`` is ``reads.replay_bombs``' rule over every room visit: on a replay of one room its
    bombs are the room read's field for field, and what it adds is beside them.  The scan appends a line a game and
    does not scan a game twice."""
    from .conftest import require_rom
    require_rom()
    assert len(ONE_ROOM) == 3
    bombs = 0
    for path in ONE_ROOM:
        theirs = reads.replay_bombs(str(path))
        found = gamebombs.game_bombs(str(path))
        assert [{key: bomb[key] for key in their} for bomb, their in zip(found['bombs'], theirs)] == theirs
        assert len(found['bombs']) == len(theirs)
        for bomb in found['bombs']:
            assert not bomb['rock'] and not (bomb['own_miss'] and bomb['wasted'])       # a dungeon; one class only
            assert set(bomb) - set(theirs[0]) == {'rock', 'own_miss', 'own', 'cut', 'frame', 'visit', 'step', 'cave',
                                                  'walls'}
        bombs += len(theirs)
    assert bombs >= 3
    out = tmp_path / 'scan.jsonl'
    assert gamebombs.scan(out, [str(ONE_ROOM[0].parent)], limit=2, procs=1, log=lambda text: None) == 0
    assert len(gamebombs.load_games([out])) == 2
    assert gamebombs.scan(out, [str(ONE_ROOM[0].parent)], procs=1, log=lambda text: None) == 0
    games = gamebombs.load_games([out])
    assert sorted(game['path'] for game in games) == [str(path) for path in ONE_ROOM]
    assert len(out.read_text(encoding='utf-8').splitlines()) == 3
    assert sum(len(game['bombs']) for game in games) == bombs
    assert gamebombs.scan(out, [str(ONE_ROOM[0].parent)], procs=1, log=lambda text: None) == 0    # nothing left
    assert len(out.read_text(encoding='utf-8').splitlines()) == 3


def _game(name: str, bombs: list, visits: list, cheats=None) -> dict:
    """A scanned game: ``visits`` as (index, used, placed, laid at the wall, granted)."""
    rows = []
    for index, used, placed, wall, granted in visits:
        row = dict.fromkeys(gamebombs.VISIT_KEYS, 0)
        row.update(index=index, level=8, room='0x3e', bombs_used=used, bomb_placed=placed, wall_bomb_laid=wall,
                   cheated_bombs=granted)
        rows.append([row[key] for key in gamebombs.VISIT_KEYS])
    return {'path': name, 'ending': 'win' if 'win' in name else 'death', 'frames': 100, 'seed': 0,
            'cheats': cheats or {}, 'bombs': bombs, 'visits': rows}


def _laid(frame: int, visit: int = 0, **fields) -> dict:
    return {**_bomb(room='8x3e', **{key: value for key, value in fields.items() if key != 'own_miss'}),
            'own_miss': fields.get('own_miss', False), 'frame': frame, 'visit': visit, 'rock': False, 'own': 0,
            'cut': False, 'step': 1, 'cave': False, 'walls': [1, 1]}


def test_whole_games_split_wall_bombs_by_the_records_and_count_a_game_and_a_win():
    # visit 0's record laid one bomb at its wall: of the two whose blast opened a wall the first is the wall bomb,
    # the second (laid to kill, it opened a wall off the route) a weapon bomb, wasted
    win = _game('00000001-win.tfreplay', [_laid(10, wall=True), _laid(20, wall=True, wasted=True),
                                          _laid(30, wasted=True), _laid(40, own_miss=True), _laid(50, killed_first=True)],
                [(0, 6, 5, 1, 2)], cheats={'bombs': 2})
    lost = _game('00000002-death.tfreplay', [_laid(10)], [(0, 1, 1, 0, 0)])
    clean = _game('00000003-win.tfreplay', [_laid(10, wasted=True)], [(0, 1, 1, 0, 0)])
    games = [win, lost, clean]
    assert gamebombs.split_walls(games) == 1
    assert [bomb['as_wall'] for bomb in win['bombs']] == [True, False, False, False, False]
    assert dict(gamebombs.record_counts(win)) == {'used': 6, 'wall': 1, 'weapon': 5, 'granted': 2, 'own': 4,
                                                  'placed': 5}
    assert gamebombs.won(win) and not gamebombs.won(lost)
    text = gamebombs.report(games, 'three games')
    assert '## three games: 3 games scanned, 2 won' in text
    # wasted: 2 + 0 + 1 over three games, 2 + 1 over two wins; the standard errors over games
    assert '| **weapon bombs wasted by a swing** | 1.000 ± 0.577 | 1.500 ± 0.500 |' in text
    assert "| weapon bombs: the bomb's own miss | 0.333 ± 0.333 | 0.500 ± 0.500 |" in text
    assert '| weapon bombs: target killed first | 0.333 ± 0.333 | 0.500 ± 0.500 |' in text
    assert '| · weapon bombs (the scan) | 2.00 ± 1.00 | 2.50 ± 1.50 |' in text
    assert '| · granted (the records) | 0.67 ± 0.67 | 1.00 ± 1.00 |' in text
    assert '| 8x3e | 1.000 ± 0.577 | 2.00 | 50% |' in text
    assert '**Wins with nothing cheated** (1): wasted by a swing 1.000 ± nan a win' in text
    assert "by it the headline would be 0.667 a game instead of 1.000" in text
    assert gamebombs.mean_se([1, 2, 3]) == (2.0, pytest.approx(math.sqrt(1 / 3)))
    share, error = gamebombs.ratio_se([1, 1], [2, 2])
    assert share == 0.5 and error == 0.0

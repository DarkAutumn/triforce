"""A landing's products from its two official sets of whole games (triforce.land_products, room_stats' whole-game
scopes, the dungeon table): a small fixture of synthetic whole games on the real d3first route."""

import json
import subprocess
from pathlib import Path

import pytest

from triforce import _native, jobs, land, land_products, paths, room_stats, run_stats, store

ROUTE = 'd3first'
PLAN = list(_native.route_steps(ROUTE))
POWER_ON = {'start_from': None, 'power_on': {'name': 'LINK'}, 'stop_at': None, 'stop_step': None, 'route': ROUTE,
            'clips': True}
D3, D3_OUT, POST_D3_OUT, D9 = (room_stats.state_step(PLAN, state) for state in ('3_7cs_0', '0_74c_0', '4_71s_0',
                                                                                  '9_76s_0'))


def _visit(step: int, outcome: str = 'exit-correct', hits: int = 0, **cheated) -> dict:
    room = PLAN[step]
    return {'index': step, 'level': room['level'], 'room': f"0x{room['room']:02x}", 'in_cave': room['in_cave'],
            'step': step, 'outcome': outcome, 'specialist': room['specialist'], 'health_in': 3.0, 'max_health': 3,
            'health_out': 2.0 if hits else 3.0, 'hearts_healed': 0.0, 'frames': 100, 'steps': 10, 'hits': hits,
            'cheated_bombs': 0, 'cheated_keys': 0, 'cheated_rupees': 0, **cheated}


def _game(seed: int, end: str, at: int = len(PLAN), frames: int = 0, detour: bool = False, **cheated) -> dict:
    """A whole game: every route step to ``at`` left correctly (one hit in each), then a win (ended by the milestone
    record a won chain run has) or a death or a stuck run in ``at``'s room; ``cheated`` items taken in its first
    room; ``detour``: inside Dungeon 3 it walks back into the entrance room and through a room off the route."""
    rooms = [_visit(step, hits=1, **(cheated if step == 0 else {})) for step in range(min(at, len(PLAN)))]
    if detour:
        back = [_visit(D3, hits=0), {**_visit(D3 + 1, 'exit-wrong'), 'step': None}]
        rooms[D3 + 3:D3 + 3] = back
    if end == 'win':
        result, reason = 'success', 'the game ended in (level 9, room 0x32)'
        rooms.append({**_visit(len(PLAN) - 1, 'milestone'), 'step': None, 'frames': 0, 'steps': 0, 'hits': 0})
    else:
        rooms.append(_visit(at, 'death' if end == 'death' else 'stuck', hits=1))
        room = PLAN[at]
        result = 'failure'
        reason = (f"died in (level {room['level']}, room 0x{room['room']:02x})" if end == 'death' else
                  f"room 0x{room['room']:02x} stalled: no room progress")
    return {'route': ROUTE, 'seed': seed, 'result': result, 'reason': reason, 'clips': True,
            'frames': frames or 100 * len(rooms), 'steps': 10 * len(rooms), 'rooms': rooms}


# seed -> the game: the best is seed 1 (nothing cheated, fewer frames than seed 10), the worst seed 2 (died before
# Dungeon 3), stuck runs in two rooms (seeds 4 and 11 in post-d3's first room, seed 8 further on); seeds 5 and 9 walk
# back to Dungeon 3's entrance (entered once, from the first visit).
GAMES = {
    'route-po': [_game(0, 'win', frames=1000, cheated_bombs=1), _game(1, 'win', frames=1200),
                 _game(2, 'death', 3), _game(3, 'death', D3 + 4), _game(4, 'stuck', D3_OUT + 1),
                 _game(5, 'win', frames=1100, detour=True, cheated_keys=1)],
    'route-po-fresh': [_game(6, 'win', frames=900, cheated_rupees=2), _game(7, 'death', D9 + 2),
                       _game(8, 'stuck', 100), _game(9, 'death', D3 + 4, detour=True), _game(10, 'win', frames=1300),
                       _game(11, 'stuck', D3_OUT + 1)],
}


@pytest.fixture
def measurement(tmp_path) -> Path:
    """The two sets as a landing plays them: ``<set>/`` a stand-in replay a game, ``chains/<set>.jsonl`` with its
    meta and statistics (``run_stats.compute_chain``, as ``eval-chain`` writes them)."""
    folder = tmp_path / 'measurement'
    (folder / 'chains').mkdir(parents=True)
    for name, games in GAMES.items():
        (folder / name).mkdir()
        for game in games:
            ending = 'win' if game['result'] == 'success' else 'death'
            (folder / name / f"{game['seed']:08d}-{ending}.tfreplay").write_bytes(f'{name} {game["seed"]}'.encode())
        chain = folder / 'chains' / f'{name}.jsonl'
        chain.write_text(''.join(json.dumps(game) + '\n' for game in games))
        meta = {'provenance': POWER_ON, 'batches': [{'first_seed': games[0]['seed'], 'runs': len(games)}],
                'manifest': {'code': {'commit': 'c0ffee'}}}
        chain.with_name(chain.name + '.meta.json').write_text(json.dumps(meta))
        run_stats.stats_path(chain).write_text(json.dumps(run_stats.compute_chain(chain)))
    return folder


@pytest.fixture
def made(measurement, tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(jobs, 'ENFORCE', False)
    out = tmp_path / 'products'
    land_products.products('9.9.9.6', [measurement], out, models_dir=tmp_path / 'no-models')
    return out


def _rows(out: Path) -> dict:
    return {row['name']: row for row in json.loads((out / 'dungeons.json').read_text())['rows']}


def test_a_segment_counts_the_games_that_entered_it_and_those_that_finished_it(made):
    rows = _rows(made)
    assert (rows['game']['entered'], rows['game']['finished']) == (12, 5)
    assert (rows['d3']['entered'], rows['d3']['finished']) == (11, 9)          # seed 2 died before Dungeon 3
    assert (rows['post-d3']['entered'], rows['post-d3']['finished']) == (9, 7)  # only the games out of Dungeon 3
    assert (rows['d9']['entered'], rows['d9']['finished']) == (6, 5)            # the five wins and seed 7
    assert rows['d3']['rate'] == pytest.approx(9 / 11, abs=1e-5)                # room_stats' five digits
    assert rows['d3']['se'] == pytest.approx((9 / 11 * 2 / 11 / 11) ** .5, abs=1e-5)
    d3_room = room_stats.room_key(PLAN[D3 + 4]['level'], PLAN[D3 + 4]['room'], PLAN[D3 + 4]['in_cave'])
    assert rows['d3']['ended_in'] == [{'room': d3_room, 'runs': 2}]
    room = next(r for r in rows['d3']['rooms'] if r['room'] == d3_room)
    assert (room['deaths'], room['entered'], room['hits_per_visit']) == (2, 11, 1)
    assert '| d3 | 3_7cs_0 → 0_74c_0 | 11 | 9 | 81.8 ± 11.6% |' in (made / 'dungeons.md').read_text()


def test_the_room_statistics_read_the_whole_games_from_each_scopes_start(made):
    data = room_stats.read(made / room_stats.LANDED)
    assert data['whole_games'] and data['route'] == ROUTE
    d3 = data['scopes']['d3']
    assert (d3['runs'], d3['arrived'], d3['games'], d3['from']) == (11, 9, 12, 'whole games')
    assert data['scopes']['game-start']['runs'] == 12
    assert [source['file'] for source in d3['files']] == ['route-po.jsonl', 'route-po-fresh.jsonl']


def test_the_record_is_the_250_tests_over_every_game_and_keeps_the_landings_best(made):
    record = json.loads((made / land_products.RECORD).read_text())
    assert (record['test'], record['version'], record['won'], record['seeds']['runs']) == ('official-sets', '9.9.9.6',
                                                                                         5, 12)
    assert record['endings'] == {'win': 5, 'death': 4, 'stuck': 3, 'error': 0}
    assert [s['name'] for s in record['sets']] == ['route-po', 'route-po-fresh'] and record['commit'] == 'c0ffee'
    kept = {k['seed']: k['reasons'] for k in record['kept']}
    assert kept[1] == ['best'] and kept[2] == ['worst']
    stuck = [seed for seed, reasons in kept.items() if reasons[0].startswith('stuck-')]
    assert stuck == [4, 8]                          # two rooms: the one that stuck twice, its lowest seed first
    assert sorted(p.name for p in (made / 'kept').iterdir()) == sorted(
        Path(k['file']).name for k in record['kept'])
    assert (made / 'kept' / 'best_00000001-win.tfreplay').read_bytes() == b'route-po 1'


def test_the_speed_card_and_the_manifest_cover_both_sets(made):
    cards = json.loads((made / 'speed.json').read_text())
    assert cards['all']['games'] == 12 and cards['all']['rate']['successes'] == 5
    assert {name: card['games'] for name, card in cards['sets'].items()} == {'route-po': 6, 'route-po-fresh': 6}
    assert cards['all']['uncheated'] == 2                                  # seeds 1 and 10
    manifest = json.loads((made / land_products.MANIFEST).read_text())
    assert (manifest['games'], manifest['won'], manifest['best']['seed']) == (12, 5, 1)
    assert set(manifest['files']) >= {'dungeons.json', 'dungeons.md', 'room-stats.json', 'record.json', 'speed.json',
                                      'speed.md', land_products.MANIFEST}


def test_products_need_whole_games_from_power_on_and_an_empty_folder(measurement, tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'ENFORCE', False)
    (tmp_path / 'full').mkdir()
    (tmp_path / 'full' / 'x').write_text('')
    with pytest.raises(land.LandError, match='empty folder'):
        land_products.products('9.9.9.6', [measurement], tmp_path / 'full')
    for name in GAMES:
        meta = measurement / 'chains' / f'{name}.jsonl.meta.json'
        meta.write_text(json.dumps({'provenance': {**POWER_ON, 'power_on': None, 'start_from': 'd3first_3_7cs_0'}}))
    with pytest.raises(land.LandError, match='no set of whole games from power on'):
        land_products.products('9.9.9.6', [measurement], tmp_path / 'out')


def test_the_filing_files_the_products_with_their_best_run_and_commits_the_record(made, measurement, tmp_path,
                                                                                  monkeypatch):
    monkeypatch.setenv(paths.SHARED_ENV, str(tmp_path / 'shared'))
    store.init()
    try:
        clean = {'bombs': 0, 'keys': 0, 'rupees': 0, 'total': 0}
        monkeypatch.setattr(land, 'replay_record', lambda path, version, kind, **fields: (
            f'{version}_best.tfreplay', {'file': f'{version}_best.tfreplay', 'cheated': clean,
                                         'board_time': '0:20.0', **fields}))
        monkeypatch.setattr(land, 'pick_best', lambda segments: {
            'segment': 'route-po', 'seed': 1, 'start': 'power-on', 'chain_frames': 1200, 'wins': 5,
            'cheated': clean, 'replay': measurement / 'route-po' / '00000001-win.tfreplay'})
        subprocess.run(['git', 'init', '-q', str(tmp_path / 'checkout')], check=True)
        repo, docs = tmp_path / 'checkout' / 'replays', tmp_path / 'checkout' / 'docs' / 'runs250'
        done = land.file_version('9.9.9.6', None, [measurement], made, repo=repo, archive=False, docs=docs)
        assert done == {'1000': 'filed', 'best': 'filed', 'stats': 'filed'}
        stats = paths.version_replays('9.9.9.6', 'stats')
        assert (stats / 'dungeons.md').is_file() and (stats / 'kept' / 'worst_00000002-death.tfreplay').is_file()
        assert (docs / '9.9.9.6.json').read_bytes() == (made / 'record.json').read_bytes()
        staged = subprocess.run(['git', '-C', str(tmp_path / 'checkout'), 'diff', '--cached', '--name-only'],
                                capture_output=True, text=True, check=True).stdout.split()
        assert 'docs/runs250/9.9.9.6.json' in staged
        found = land.describe(store.version_replays('9.9.9.6'))
        assert (found['stats']['games'], found['stats']['won']) == (12, 5)
        assert any(line.startswith('  stats   ') for line in land.lookup_lines(found))
        assert room_stats.landed() == stats / room_stats.LANDED
    finally:
        store.make_writable(tmp_path / 'shared')


def test_products_of_another_measurement_are_refused(made, measurement, tmp_path, monkeypatch):
    monkeypatch.setenv(paths.SHARED_ENV, str(tmp_path / 'shared'))
    store.init()
    try:
        store.file_replays('9.9.9.6', '1000', {'a': b'x'}, {}, source='t')
        store.file_replays('9.9.9.6', 'best', {'a': b'x'}, {'best': {'seed': 6}}, source='t')
        with pytest.raises(land.LandError, match="products' best run is seed 1, the landing's 6"):
            land.file_version('9.9.9.6', None, [], made, repo=tmp_path / 'r', archive=False, docs=tmp_path / 'd')
        with pytest.raises(land.LandError, match='the products of 9.9.9.6, not 9.9.9.5'):
            land.products_files(made, '9.9.9.5')
    finally:
        store.make_writable(tmp_path / 'shared')


def test_every_game_that_enters_a_segment_finishes_it_or_ends_in_it(made):
    rows = json.loads((made / 'dungeons.json').read_text())['rows']
    for row in rows:
        assert row['entered'] == row['finished'] + sum(row['endings'].values()), row['name']
    for before, after in zip(rows[1:], rows[2:]):                   # each segment starts where the one before ends
        assert before['finished'] == after['entered'], (before['name'], after['name'])
    assert rows[0]['finished'] == rows[-1]['finished'] == 5         # the game, and Dungeon 9: the wins
    d3 = {r['room']: r for r in rows[2]['rooms']}
    entrance = room_stats.room_key(PLAN[D3]['level'], PLAN[D3]['room'], PLAN[D3]['in_cave'])
    assert d3[entrance]['entered'] == 11 and d3[entrance]['visits'] == 13   # seeds 5 and 9 walked back into it


def test_the_landings_best_is_kept_where_the_250_tests_ranking_would_differ():
    fr = land_products.full_runs()
    facts = fr.route_facts(PLAN)
    games = [_game(0, 'win', frames=900, cheated_keys=1), _game(1, 'win', frames=1000, cheated_rupees=1),
             _game(2, 'death', 3)]
    assert fr.best([fr.score(g, facts) for g in games])['seed'] == 1     # full_runs: bombs and keys first
    kept = land_products.kept_runs(fr, games, facts, best_seed=0)          # the landing: every item, then frames
    assert kept == [{'seed': 0, 'reasons': ['best']}, {'seed': 2, 'reasons': ['worst']}]
    alone = land_products.kept_runs(fr, [games[2]], facts, best_seed=2)
    assert alone == [{'seed': 2, 'reasons': ['best', 'worst']}]


def test_the_official_sets_are_the_two_of_one_team_on_distinct_seeds(measurement):
    assert [s.name for s in land_products.official_sets([measurement])] == ['route-po', 'route-po-fresh']
    fresh = measurement / 'chains' / 'route-po-fresh.jsonl.meta.json'
    meta = json.loads(fresh.read_text())
    fresh.write_text(json.dumps({**meta, 'provenance': {**POWER_ON, 'models': [{'name': 'zol',
                                                                                  'checkpoint_sha1': 'f00'}]}}))
    with pytest.raises(land.LandError, match='played by different teams'):
        land_products.official_sets([measurement])
    fresh.write_text(json.dumps(meta))
    (measurement / 'chains' / 'route-po-fresh.jsonl').write_text(
        ''.join(json.dumps({**game, 'seed': game['seed'] - 6}) + '\n' for game in GAMES['route-po-fresh']))
    for path in (measurement / 'route-po-fresh').iterdir():
        path.rename(path.with_name(f"{int(path.name[:8]) - 6:08d}{path.name[8:]}"))
    with pytest.raises(land.LandError, match='share seeds'):
        land_products.official_sets([measurement])
    (measurement / 'route-po-fresh').rename(measurement / 'route-po-2')
    (measurement / 'chains' / 'route-po-fresh.jsonl').rename(measurement / 'chains' / 'route-po-2.jsonl')
    fresh.rename(measurement / 'chains' / 'route-po-2.jsonl.meta.json')
    with pytest.raises(land.LandError, match='route-po-2: whole games from power on beside the official sets'):
        land_products.official_sets([measurement])


def test_two_sets_join_into_one_for_the_speed_card_padding_steps_one_set_never_entered():
    def stats(seeds, enter):
        return {'provenance': {'power_on': True}, 'time': {step: {'room': '0:0x77'} for step in enter},
                'runs': {'seeds': seeds, 'result': ['w'] * len(seeds), 'end': [1000] * len(seeds),
                         'cheated_bombs': [0] * len(seeds), 'cheated_keys': [0] * len(seeds),
                         'cheated_rupees': [0] * len(seeds), 'enter': enter}}
    joined = run_stats.join_sets([stats([0, 1], {'3': [10, 11], '9': [90, 91]}), stats([2], {'3': [12]})], 'both')
    assert joined['runs']['seeds'] == [0, 1, 2]
    assert joined['runs']['enter'] == {'3': [10, 11, 12], '9': [90, 91, None]}
    with pytest.raises(ValueError, match='share seeds'):
        run_stats.join_sets([stats([0], {}), stats([0], {})], 'same')


def test_landed_room_statistics_are_the_newest_versions(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.SHARED_ENV, str(tmp_path / 'shared'))
    store.init()
    for version in ('2.0.9.0', '2.0.10.0', '2.0.8.0'):
        folder = tmp_path / 'shared' / 'replays' / version / 'stats'
        folder.mkdir(parents=True)
        (folder / room_stats.LANDED).write_text('{}')
    assert room_stats.landed().parent.parent.name == '2.0.10.0'
    assert room_stats.landed('2.0.9.0').parent.parent.name == '2.0.9.0'
    store.make_writable(tmp_path / 'shared')

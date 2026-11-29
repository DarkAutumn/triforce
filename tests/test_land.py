"""A landed version's replays (triforce.land, store.file_replays): every root is the test's tmp_path."""

import json
import os
import shutil
import stat
from pathlib import Path

import pytest

from triforce import land, paths, replay, store

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / 'corpus' / 'replays' / 'golden-d3first-single-network.tfreplay'          # META: 2.0.0.11
SINGLE = ROOT / 'corpus' / 'replays' / 'single-run-d3first-2.0.0.15-55-networks.tfreplay'   # META: 2.0.0.15, seed 106


@pytest.fixture
def shared(tmp_path, monkeypatch):
    root = tmp_path / 'shared'
    monkeypatch.setenv(paths.SHARED_ENV, str(root))
    store.init()
    yield root
    store.make_writable(root)


def _record(seed: int, result: str = 'success', frames: int = 1000, bombs: int = 0, keys: int = 0) -> dict:
    return {'seed': seed, 'result': result, 'frames': frames,
            'rooms': [{'cheated_bombs': bombs, 'cheated_keys': 0}, {'cheated_keys': keys, 'cheated_rupees': 0}]}


def _segment(folder: Path, name: str, records: list, provenance: dict, tag: str = 'v1k', data=None) -> Path:
    """A measurement's segment: one replay a record (``data`` its bytes, else a stand-in) and its records under
    ``chains/<tag>-<name>.jsonl``."""
    (folder / name).mkdir(parents=True)
    for record in records:
        ending = 'win' if record['result'] == 'success' else 'death'
        (folder / name / f"{record['seed']:08d}-{ending}.tfreplay").write_bytes(data or f'{name} {record}'.encode())
    (folder / 'chains').mkdir(exist_ok=True)
    chain = folder / 'chains' / f'{tag}-{name}.jsonl'
    chain.write_text(''.join(json.dumps(record) + '\n' for record in records))
    chain.with_name(chain.name + '.meta.json').write_text(json.dumps({'provenance': provenance}))
    return chain


POWER_ON = {'start_from': None, 'power_on': {'name': 'LINK'}, 'stop_at': None, 'stop_step': None}
START = {'start_from': None, 'power_on': None, 'stop_at': None, 'stop_step': None}
LEG = {'start_from': 'd3first_3_7cs_0', 'power_on': None, 'stop_at': None, 'stop_step': 24}


def test_a_part_is_filed_once_read_only_and_verified(shared, tmp_path):
    source = tmp_path / 'a.tfreplay'
    source.write_bytes(b'replay')
    row = store.file_replays('9.9.9.9', '250', {'kept/a.tfreplay': source, 'runs250.json': b'{}'}, {'runs': 1},
                             source=str(tmp_path))
    part = shared / 'replays' / '9.9.9.9' / '250'
    assert row['path'] == str(part) == str(paths.version_replays('9.9.9.9', '250'))
    assert (row['files'], row['info']) == (2, {'runs': 1})
    assert (part / 'kept' / 'a.tfreplay').read_bytes() == b'replay'
    assert stat.S_IMODE((part / 'kept' / 'a.tfreplay').stat().st_mode) == 0o444
    assert stat.S_IMODE(part.stat().st_mode) == 0o555
    assert not [p for p in part.parent.iterdir() if p.name.startswith('.')]      # no staging left
    with pytest.raises(store.StoreError, match='filed'):
        store.file_replays('9.9.9.9', '250', {'x': b'other'}, {}, source='again')
    assert store.verify_replays('9.9.9.9') == []
    target = part / 'runs250.json'
    target.chmod(0o644)
    target.write_bytes(b'{"changed": 1}')
    assert store.verify_replays('9.9.9.9')[0].startswith('250:')
    assert json.loads((shared / 'layout.json').read_text())['replays'] == str(shared / 'replays')


def test_a_failed_filing_leaves_nothing(shared, tmp_path):
    with pytest.raises(paths.MissingError):
        store.file_replays('9.9.9.9', 'best', {'a.tfreplay': tmp_path / 'missing'}, {}, source='nowhere')
    with pytest.raises(store.StoreError, match='inside'):
        store.file_replays('9.9.9.9', 'best', {'../a': b'x'}, {}, source='nowhere')
    assert store.version_replays('9.9.9.9') == []
    assert not list((shared / 'replays' / '9.9.9.9').iterdir())


def test_a_version_is_named_by_the_landing_four_numbers(shared):
    for bad in ('2.0.1', 'v2.0.1.0', '2.0.1.0-po', '', None):
        with pytest.raises(store.StoreError, match='not a version'):
            store.check_version(bad)
    assert store.check_version('2.0.1.10') == '2.0.1.10'
    with pytest.raises(ValueError, match='unknown replays part'):
        paths.version_replays('2.0.1.0', 'good-runs')


def test_the_best_run_is_the_fewest_cheated_then_the_fewest_frames_from_power_on(tmp_path):
    folder = tmp_path / 'm'
    _segment(folder, 'route-po', [_record(0, frames=900, bombs=1), _record(1, frames=1200),
                                  _record(2, frames=1100, keys=0), _record(3, 'failure', frames=10)], POWER_ON)
    _segment(folder, 'route', [_record(0, frames=500)], START)           # better, but from the start state
    _segment(folder, 'post-d1', [_record(0, frames=10)], LEG, tag='v1k')   # a leg, never a whole game
    _segment(folder, 'd1', [_record(0, frames=5)], LEG)
    (folder / 'notes.md').write_text('compare')
    segments, notes = land.read_measurement([folder])
    assert sorted(segments) == ['d1', 'post-d1', 'route', 'route-po'] and list(notes) == ['notes.md']
    assert segments['post-d1'].chain.name == 'v1k-post-d1.jsonl'           # the longest segment name, not d1
    best = land.pick_best(segments)
    assert (best['segment'], best['seed'], best['start'], best['wins']) == ('route-po', 2, 'power-on', 3)
    assert best['replay'].name == '00000002-win.tfreplay'
    del segments['route-po']
    assert land.pick_best(segments)['segment'] == 'route'                 # no whole game from power on: the start
    del segments['route']
    with pytest.raises(land.LandError, match='no whole game'):
        land.pick_best(segments)


def test_a_measurement_must_hold_every_runs_replay_and_records(tmp_path):
    folder = tmp_path / 'm'
    _segment(folder, 'route-po', [_record(0), _record(1)], POWER_ON)
    (folder / 'route-po' / '00000001-win.tfreplay').unlink()
    with pytest.raises(land.LandError, match='1 replays of 2 runs'):
        land.read_measurement([folder])
    (folder / 'd9').mkdir()
    (folder / 'd9' / '00000000-win.tfreplay').write_bytes(b'x')
    with pytest.raises(land.LandError, match='no records'):
        land.read_measurement([folder])


def test_the_measurement_is_every_segment_to_its_checkpoint_and_the_whole_game_from_power_on():
    chains = dict(land.measurement_chains())
    assert len(chains) == 19 and list(chains)[-1] == land.WHOLE
    assert chains['full'][-2:] == ['--stop-at', 'step:24']
    assert chains['d4'][-4:] == ['--from', '4_71s_0', '--stop-at', 'step:53']
    assert chains['post-d8'][-2:] == ['--from', '0_6dc_0'] and chains['d9'][-2:] == ['--from', '9_76s_0']
    assert chains[land.WHOLE][-1] == '--power-on' and '--stop-at' not in chains[land.WHOLE]
    assert all(chain[:2] == ['--runs', '1000'] for chain in chains.values())


def test_a_landing_files_its_parts_under_the_version_it_names(shared, tmp_path, capsys):
    record = replay.chain_records([SINGLE])[0][0]          # the replay's own chain record: seed 106, a win
    folder = tmp_path / 'measurement'
    _segment(folder, 'route-po', [record], POWER_ON, data=SINGLE.read_bytes())
    _segment(folder, 'd3', [_record(0, 'failure')], LEG)
    runs250 = tmp_path / 'runs250'
    (runs250 / 'kept').mkdir(parents=True)
    (runs250 / 'runs250.json').write_text(json.dumps({'version': '9.9.9.9', 'won': 1, 'seeds': {'runs': 2}}))
    (runs250 / 'kept' / 'best_00000000-win.tfreplay').write_bytes(b'kept')
    repo = tmp_path / 'replays'
    done = land.file_version('9.9.9.9', GOLDEN, [folder], runs250, repo=repo, archive=False)
    assert done == {'1000': 'filed', 'best': 'filed', '250': 'filed'}
    best_dir = paths.version_replays('9.9.9.9', 'best')
    names = sorted(path.name for path in best_dir.iterdir())
    assert all(name.startswith('9.9.9.9_d3first_') for name in names) and len(names) == 4
    golden_name = next(name for name in names if '_golden_' in name and name.endswith('.tfreplay'))
    best_name = next(name for name in names if '_single-run_' in name and name.endswith('.tfreplay'))
    assert (best_dir / best_name).read_bytes() == SINGLE.read_bytes()
    assert sorted(path.name for path in repo.iterdir()) == sorted([golden_name, best_name])     # git's replays/
    best = json.loads((best_dir / best_name.replace('.tfreplay', '.json')).read_text())
    assert (best['version'], best['meta_version'], best['seed'], best['start']) == ('9.9.9.9', '2.0.0.15', 106,
                                                                                    'power-on')
    assert best['cheated'] == {'bombs': 1, 'keys': 0, 'rupees': 0, 'total': 1} and best['board_time']
    assert best['in_1000'] == '1000/route-po/00000106-win.tfreplay'
    golden = json.loads((best_dir / golden_name.replace('.tfreplay', '.json')).read_text())
    assert (golden['kind'], golden['meta_version']) == ('golden', '2.0.0.11')
    thousand = paths.version_replays('9.9.9.9', '1000')
    assert sorted(os.listdir(thousand)) == ['chains', 'd3', 'route-po']
    assert sorted(os.listdir(thousand / 'chains')) == ['d3.jsonl', 'd3.jsonl.meta.json', 'route-po.jsonl',
                                                       'route-po.jsonl.meta.json']
    assert (paths.version_replays('9.9.9.9', '250') / 'kept' / 'best_00000000-win.tfreplay').read_bytes() == b'kept'
    capsys.readouterr()
    assert land.show('9.9.9.9') == 0
    shown = capsys.readouterr().out
    assert str(best_dir / golden_name) in shown and 'seed 106 of route-po (from power-on)' in shown
    assert 'route-po 1 of 1 won' in shown and '1 of 2 won' in shown
    # Again: nothing is filed twice; what is filed is verified.
    shutil.rmtree(folder)
    assert land.file_version('9.9.9.9', GOLDEN, [folder], runs250, repo=repo, archive=False) == {
        'best': 'verified', '1000': 'verified', '250': 'verified'}
    assert land.lookup_main([]) == 0 and '9.9.9.9' in capsys.readouterr().out

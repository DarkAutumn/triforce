"""A landed version's replays (triforce.land, store.file_replays): every root is the test's tmp_path."""

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from triforce import golden, land, lead, paths, replay, store
from triforce.eval_batch import route_segments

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


def _audit(op: str) -> list:
    return [row for row in store.audit_log() if row['op'] == op]


POWER_ON = {'start_from': None, 'power_on': {'name': 'LINK'}, 'stop_at': None, 'stop_step': None}
START = {'start_from': None, 'power_on': None, 'stop_at': None, 'stop_step': None}
LEG = {'start_from': 'd3first_3_7cs_0', 'power_on': None, 'stop_at': None, 'stop_step': 24}


# ------------------------------------------------------------------------------------------------ the store's part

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
    assert len(_audit('replays-file')) == 1                                       # none for the refusal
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
    assert store.version_replays('9.9.9.9') == [] and _audit('replays-file') == []
    assert not list((shared / 'replays' / '9.9.9.9').iterdir())


def test_what_a_stopped_filing_left_is_reported_then_removed(shared):
    version = shared / 'replays' / '9.9.9.9'
    stale = version / '.best.filing-999999999'          # a killed process's staging (no such pid)
    (stale / 'kept').mkdir(parents=True)
    (version / 'best').mkdir()                          # renamed into place, its transaction failed: no row
    (version / 'best' / 'a').write_bytes(b'half')
    store.make_readonly(version / 'best')
    assert len(store.verify_replays('9.9.9.9')) == 2 and store.verify_replays('9.9.9.9', strays=False) == []
    store.file_replays('9.9.9.9', 'best', {'a': b'whole'}, {}, source='again')
    assert sorted(p.name for p in version.iterdir()) == ['best'] and (version / 'best' / 'a').read_bytes() == b'whole'
    assert store.verify_replays('9.9.9.9') == [] and len(_audit('replays-sweep')) == 1


def test_a_version_is_named_by_the_landing_four_numbers(shared):
    for bad in ('2.0.1', 'v2.0.1.0', '2.0.1.0-po', '', None):
        with pytest.raises(store.StoreError, match='not a version'):
            store.check_version(bad)
    assert store.check_version('2.0.1.10') == '2.0.1.10'
    with pytest.raises(ValueError, match='unknown replays part'):
        paths.version_replays('2.0.1.0', 'good-runs')


def test_the_lead_backs_up_and_deletes_a_part(shared, tmp_path):
    store.file_replays('9.9.9.9', '250', {'runs250.json': b'{}'}, {}, source='t')
    assert 'replays/9.9.9.9/250' in lead.backup(tmp_path / 'backup', apply=False, out=lambda _: None)
    assert lead.delete('replays', '9.9.9.9/250') == "deleted 9.9.9.9's 250 replays"
    assert store.version_replays('9.9.9.9') == [] and not paths.version_replays('9.9.9.9', '250').exists()
    with pytest.raises(paths.MissingError):
        lead.delete('replays', '9.9.9.9/best')


# ------------------------------------------------------------------------------------------------ the best run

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


def test_ties_go_to_the_lowest_seed_across_folders_and_power_on_never_falls_back(tmp_path):
    _segment(tmp_path / 'a', 'route-po', [_record(7, frames=1000), _record(3, frames=1000)], POWER_ON)
    _segment(tmp_path / 'b', 'route-po2', [_record(5, frames=1000)], POWER_ON)
    segments, _ = land.read_measurement([tmp_path / 'a', tmp_path / 'b'])
    best = land.pick_best(segments)
    assert (best['segment'], best['seed'], best['wins']) == ('route-po', 3, 3)
    _segment(tmp_path / 'c', 'route-po', [_record(0, 'failure')], POWER_ON)
    _segment(tmp_path / 'c', 'route', [_record(0, frames=10)], START)
    with pytest.raises(land.LandError, match='no whole game from power-on won'):
        land.pick_best(land.read_measurement([tmp_path / 'c'])[0])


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
    with pytest.raises(land.LandError, match='two --also folders'):
        land.also_files([tmp_path / 'x' / 'same', tmp_path / 'y' / 'same'])


def test_the_measurement_is_the_two_official_sets_from_power_on_and_the_segments_stay_a_tool():
    """The owner (Dec 18): no segment chain and no 250 test in a landing, only the two whole-game sets."""
    chains = dict(land.measurement_chains())
    assert list(chains) == [land.WHOLE, land.FRESH]
    assert chains[land.WHOLE][-1] == '--power-on' and '--first-seed' not in chains[land.WHOLE]
    assert chains[land.FRESH][-3:] == ['--power-on', '--first-seed', '1000']       # 2.0.4.0's: 1000-1999
    assert all(chain[:2] == ['--runs', '1000'] for chain in chains.values())
    segments = dict(land.segment_chains())
    names = [item.split(':')[0] for item in route_segments(land.ROUTE).segments.split()]
    assert list(segments) == names
    cuts = golden.checkpoints(land.ROUTE)
    stops = {name: int(chain[chain.index('--stop-at') + 1].split(':')[1]) for name, chain in segments.items()
             if '--stop-at' in chain}
    assert stops['game-start'] == cuts[0] and set(stops.values()) == set(cuts)
    assert len(segments) - len(stops) == 2                               # the last two legs


def test_the_final_models_official_sets_are_one_flag(driver, capsys):
    """The owner (Dec 14): the final accepted model's two whole-game sets are 2,500 games each, 0-2499 and 2500-4999."""
    chains = dict(land.measurement_chains(2500))
    assert chains[land.WHOLE][:2] == chains[land.FRESH][:2] == ['--runs', '2500']
    assert chains[land.FRESH][-2:] == ['--first-seed', '2500']
    assert _land('--runs', '2500', '--plan') == 0 and driver.commands == []
    printed = capsys.readouterr().out
    for piece in ('9.9.9.7-2.5k-route-po', '9.9.9.7-2.5k-route-po-fresh', '9.9.9.7-products'):
        assert f' {piece} ' in printed
    assert '1k-d9' not in printed and 'runs250' not in printed
    assert f"--measurement {driver.work / '1000'} --out {driver.work / 'stats'}" in printed


# ------------------------------------------------------------------------------------------------ git's replays/

def _git_repo(path: Path) -> Path:
    subprocess.run(['git', 'init', '-q', str(path)], check=True)
    return path / 'replays'


def test_a_check_in_stages_in_git_and_refuses_other_bytes_writing_nothing(tmp_path):
    repo = _git_repo(tmp_path / 'checkout')
    source = tmp_path / 'a.tfreplay'
    source.write_bytes(b'a')
    land.check_in(repo, {'a.tfreplay': source})
    staged = subprocess.run(['git', '-C', str(repo), 'diff', '--cached', '--name-only'], capture_output=True,
                            text=True, check=True).stdout.split()
    assert staged == ['replays/a.tfreplay']
    other = tmp_path / 'b.tfreplay'
    other.write_bytes(b'b')
    with pytest.raises(land.LandError, match='other bytes'):
        land.check_in(repo, {'b.tfreplay': other, 'a.tfreplay': other})
    assert sorted(p.name for p in repo.iterdir()) == ['a.tfreplay']


def test_a_landing_files_its_parts_under_the_version_it_names(shared, tmp_path, monkeypatch, capsys):
    record = replay.chain_records([SINGLE])[0][0]          # the replay's own chain record: seed 106, a win
    folder = tmp_path / 'measurement'
    _segment(folder, 'route-po', [record], POWER_ON, data=SINGLE.read_bytes())
    _segment(folder, 'd3', [_record(0, 'failure')], LEG)
    products = tmp_path / 'products'                    # a `land products` folder (tests/test_land_products.py)
    (products / 'kept').mkdir(parents=True)
    (products / 'products.json').write_text(json.dumps({
        'version': '9.9.9.9', 'games': 1, 'won': 1, 'sets': [{'name': 'route-po', 'runs': 1, 'won': 1}],
        'best': {'seed': 106},
        'kept': [{'seed': 106, 'reasons': ['best'], 'file': 'kept/best_00000106-win.tfreplay'}]}))
    (products / 'record.json').write_text('{"test": "official-sets"}\n')
    (products / 'kept' / 'best_00000106-win.tfreplay').write_bytes(b'kept')
    repo = _git_repo(tmp_path / 'checkout')
    docs = tmp_path / 'checkout' / 'docs' / 'runs250'
    # The filing stops after 1000/ (a killed job, a full disk): the next one finishes from the filed 1000/.
    file_replays = store.file_replays

    def stop_at_best(version, part, *args, **kwargs):
        if part == 'best':
            raise OSError('the disk is full')
        return file_replays(version, part, *args, **kwargs)
    monkeypatch.setattr(store, 'file_replays', stop_at_best)
    with pytest.raises(OSError):
        land.file_version('9.9.9.9', GOLDEN, [folder], products, repo=repo, archive=False, docs=docs)
    monkeypatch.setattr(store, 'file_replays', file_replays)
    assert [row['part'] for row in store.version_replays('9.9.9.9')] == ['1000']
    shutil.rmtree(folder)
    # git add fails (another agent holds the index): best/ is filed, the check-in comes with the next run.
    real_git = land._git

    def locked(path, *args):
        if args[0] == 'add':
            raise land.LandError('git add in replays failed (exit 128): index.lock exists')
        return real_git(path, *args)
    monkeypatch.setattr(land, '_git', locked)
    with pytest.raises(land.LandError, match='index.lock'):
        land.file_version('9.9.9.9', GOLDEN, [folder], products, repo=repo, archive=False, docs=docs)
    monkeypatch.setattr(land, '_git', real_git)
    assert [row['part'] for row in store.version_replays('9.9.9.9')] == ['best', '1000', 'stats']
    assert land.file_version('9.9.9.9', None, [], products, repo=repo, archive=False, docs=docs) == {
        'best': 'verified', '1000': 'verified', 'stats': 'verified'}
    assert len(_audit('replays-file')) == 3
    best_dir = paths.version_replays('9.9.9.9', 'best')
    names = sorted(path.name for path in best_dir.iterdir())
    assert all(name.startswith('9.9.9.9_d3first_') for name in names) and len(names) == 4
    golden_name = next(name for name in names if '_golden_' in name and name.endswith('.tfreplay'))
    best_name = next(name for name in names if '_single-run_' in name and name.endswith('.tfreplay'))
    assert (best_dir / best_name).read_bytes() == SINGLE.read_bytes()
    staged = subprocess.run(['git', '-C', str(repo), 'diff', '--cached', '--name-only'], capture_output=True,
                            text=True, check=True).stdout.split()
    assert sorted(staged) == sorted([*(f'replays/{name}' for name in (golden_name, best_name)),
                                     'docs/runs250/9.9.9.9.json'])
    best = json.loads((best_dir / best_name.replace('.tfreplay', '.json')).read_text())
    assert (best['version'], best['meta_version'], best['seed'], best['start']) == ('9.9.9.9', '2.0.0.15', 106,
                                                                                    'power-on')
    assert best['cheated'] == {'bombs': 1, 'keys': 0, 'rupees': 0, 'candles': 0, 'total': 1} and best['board_time']
    assert best['in_1000'] == '1000/route-po/00000106-win.tfreplay'
    gold = json.loads((best_dir / golden_name.replace('.tfreplay', '.json')).read_text())
    assert (gold['kind'], gold['meta_version']) == ('golden', '2.0.0.11')
    thousand = paths.version_replays('9.9.9.9', '1000')
    assert sorted(os.listdir(thousand)) == ['chains', 'd3', 'route-po']
    assert sorted(os.listdir(thousand / 'chains')) == ['d3.jsonl', 'd3.jsonl.meta.json', 'route-po.jsonl',
                                                       'route-po.jsonl.meta.json']
    assert (paths.version_replays('9.9.9.9', 'stats') / 'kept' / 'best_00000106-win.tfreplay').read_bytes() == b'kept'
    capsys.readouterr()
    assert land.show('9.9.9.9') == 0
    shown = capsys.readouterr().out
    assert str(best_dir / golden_name) in shown and 'seed 106 of route-po (from power-on)' in shown
    assert '\n  golden  ' in shown and shown.index('  golden  ') < shown.index('  best    ')
    assert 'route-po 1 of 1 won' in shown and '\n  stats   ' in shown and '(1 of 1 won; the dungeon table' in shown
    assert land.lookup_main([]) == 0 and '9.9.9.9' in capsys.readouterr().out


def test_a_landing_without_a_golden_files_the_best_run_alone(shared, tmp_path, capsys):
    record = replay.chain_records([SINGLE])[0][0]
    folder = tmp_path / 'measurement'
    _segment(folder, 'route-po', [record], POWER_ON, data=SINGLE.read_bytes())
    repo = _git_repo(tmp_path / 'checkout')
    assert land.file_version('9.9.9.8', None, [folder], repo=repo, archive=False) == {'1000': 'filed',
                                                                                      'best': 'filed'}
    best_dir = paths.version_replays('9.9.9.8', 'best')
    names = sorted(path.name for path in best_dir.iterdir())
    assert len(names) == 2 and not any('_golden_' in name for name in names)
    best_name = next(name for name in names if name.endswith('.tfreplay'))
    staged = subprocess.run(['git', '-C', str(repo), 'diff', '--cached', '--name-only'], capture_output=True,
                            text=True, check=True).stdout.split()
    assert staged == [f'replays/{best_name}']
    row = next(row for row in store.version_replays('9.9.9.8') if row['part'] == 'best')
    assert 'golden' not in row['info']
    capsys.readouterr()
    assert land.show('9.9.9.8') == 0
    shown = capsys.readouterr().out
    assert '  golden  ' not in shown and 'seed 106 of route-po (from power-on)' in shown
    assert 'golden' not in land.describe(store.version_replays('9.9.9.8'))


def test_best_without_its_measurement_is_refused(shared):
    store.file_replays('9.9.9.9', 'best', {'a': b'x'}, {}, source='t')
    with pytest.raises(land.LandError, match='without its 1000'):
        land.file_version('9.9.9.9', GOLDEN, [])


# ------------------------------------------------------------------------------------------------ the driver

class Queue:
    """``triforce job`` stubbed: each detached command a unit (each chain may write its output, the products job
    its manifest), ``wait`` an exit code, units alive until told."""

    def __init__(self, monkeypatch, work: Path):
        self.work, self.commands, self.waited, self.code, self.alive, self.outputs = work, [], [], 0, set(), False
        monkeypatch.setattr(land, '_detached', self.detach)
        monkeypatch.setattr(land, '_wait', self.wait)
        monkeypatch.setattr(land, '_unit_active', lambda unit: unit in self.alive)
        monkeypatch.setattr(land, 'show', lambda version: 0)

    def detach(self, command):
        self.commands.append(command)
        unit = f'unit-{len(self.commands)}'
        self.alive.add(unit)
        return unit

    def wait(self, units):
        self.waited.append(list(units))
        if self.outputs and self.code == 0:
            for command in self.commands:
                if '--chain' in command:
                    output = Path(command[-1].split('--output ')[1].strip("'"))
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_text('')
                elif 'products' in command:
                    out = Path(command[command.index('--out') + 1])
                    read = command[command.index('--measurement') + 1:command.index('--out')]
                    out.mkdir(parents=True, exist_ok=True)
                    (out / 'products.json').write_text(json.dumps(
                        {'measurement': [str(Path(folder).resolve()) for folder in read]}))
        return self.code

    def pieces(self, start: int = 0) -> list:
        return [command[command.index('--subtask') + 1] for command in self.commands[start:]]


@pytest.fixture
def driver(shared, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'scratch', lambda *parts: tmp_path.joinpath('target', *parts))
    monkeypatch.chdir(paths.checkout())
    return Queue(monkeypatch, tmp_path / 'target' / 'land' / '9.9.9.7')


def _land(*extra) -> int:
    return land.main(['replays', '9.9.9.7', '--team', 'T', '--agent', 'A', *extra])


def test_the_plan_queues_nothing_and_another_checkout_is_refused(driver, tmp_path, monkeypatch, capsys):
    assert _land('--plan') == 0 and driver.commands == []
    printed = capsys.readouterr().out
    assert printed.count('\n# ') + printed.startswith('# ') == 3 and '# golden' not in printed
    assert '# route-po\n' in printed and '# route-po-fresh\n' in printed and '# stats\n' in printed
    monkeypatch.chdir(tmp_path)
    assert _land('--plan') == 2
    assert 'from the checkout whose code lands' in capsys.readouterr().err


def test_running_it_again_waits_on_the_live_jobs_and_queues_nothing_twice(driver, capsys):
    driver.code = 1                                              # the wait fails (its shell, or a piece)
    assert _land() == 2
    assert len(driver.commands) == 2 and 'failed' in capsys.readouterr().err
    units = land.read_units(driver.work)
    assert sorted(units) == sorted(name for name, _ in land.measurement_chains())
    assert _land() == 2                                          # every job still running: none queued again
    assert len(driver.commands) == 2 and sorted(driver.waited[-1]) == sorted(units.values())
    driver.alive.discard(units[land.FRESH])                      # the fresh set ended without its records
    (driver.work / '1000' / land.FRESH).mkdir(parents=True)
    (driver.work / '1000' / land.FRESH / '00001000-win.tfreplay').write_bytes(b'stale')
    assert _land() == 2
    assert driver.pieces(2) == ['9.9.9.7-1k-route-po-fresh'] and not (driver.work / '1000' / land.FRESH).exists()


def test_the_sets_are_read_into_products_then_filed_and_the_work_removed(driver):
    driver.outputs = True
    assert _land() == 0
    assert driver.pieces() == ['9.9.9.7-1k-route-po', '9.9.9.7-1k-route-po-fresh', '9.9.9.7-products',
                               '9.9.9.7-file']
    assert not any({'golden', '--golden', '--runs250'} & set(command) for command in driver.commands)
    products, filing = driver.commands[-2:]
    assert products[products.index('--measurement') + 1] == str(driver.work / '1000')
    assert filing[filing.index('--repo') + 1] == str(paths.checkout() / 'replays')
    assert filing[filing.index('--docs') + 1] == str(paths.checkout() / 'docs' / 'runs250')
    assert filing[filing.index('--products') + 1] == str(driver.work / 'stats')
    assert filing[filing.index('--measurement') + 1] == str(driver.work / '1000') and not driver.work.exists()


def test_an_adopted_measurement_is_read_by_a_products_job_that_is_waited_on_not_queued_twice(driver, tmp_path):
    adopted = tmp_path / 'sets'
    driver.code = 1
    assert _land('--measurement', str(adopted)) == 2               # the products job failed (or its shell died)
    assert driver.pieces() == ['9.9.9.7-products']
    assert driver.commands[0][driver.commands[0].index('--measurement') + 1] == str(adopted)
    driver.code, driver.outputs = 0, True
    assert _land('--measurement', str(adopted)) == 0               # still running: waited on, then filed
    assert driver.pieces() == ['9.9.9.7-products', '9.9.9.7-file'] and driver.waited[1] == ['unit-1']


def test_finished_products_of_this_measurement_are_filed_those_of_another_are_read_again(driver, tmp_path):
    adopted, other = tmp_path / 'sets', tmp_path / 'other'
    products = driver.work / 'stats'
    products.mkdir(parents=True)
    (products / 'products.json').write_text(json.dumps({'measurement': [str(adopted.resolve())]}))
    assert _land('--measurement', str(adopted), '--keep-work') == 0
    assert driver.pieces() == ['9.9.9.7-file']                     # done: only the filing
    driver.outputs = True
    assert _land('--measurement', str(other), '--keep-work') == 0   # another measurement's: read again
    assert driver.pieces(1) == ['9.9.9.7-products', '9.9.9.7-file']
    assert json.loads((products / 'products.json').read_text())['measurement'] == [str(other.resolve())]


def test_a_version_landed_with_its_250_test_queues_no_products(driver):
    for part in ('1000', 'best', '250'):
        store.file_replays('9.9.9.7', part, {'a': b'x'}, {}, source='t')
    assert _land() == 0 and driver.pieces() == ['9.9.9.7-file']
    assert '--products' not in driver.commands[0]


def test_an_adopted_golden_is_passed_to_the_filing(driver):
    driver.outputs = True
    assert _land('--golden', str(GOLDEN), '--keep-work') == 0 and driver.work.exists()
    filing = driver.commands[-1]
    assert filing[filing.index('--golden') + 1] == str(GOLDEN)

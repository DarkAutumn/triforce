"""``scripts/training_set.py``: the games of a measured set a training may learn from (its ``TRAINING`` seeds), as a set
the data tools read."""

import importlib.util
import json
from pathlib import Path

import pytest

from triforce.visit_index import SetFiles

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'training_set.py'
SPEC = importlib.util.spec_from_file_location('training_set', SCRIPT)
training_set = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(training_set)


@pytest.fixture(autouse=True)
def in_a_job(monkeypatch):
    monkeypatch.setattr('triforce.jobs.require_job', lambda: None)


def chain(folder: Path, seeds, name='route-po') -> Path:
    replays = folder / f'{name}-replays'
    replays.mkdir(parents=True)
    records = folder / f'{name}.jsonl'
    with open(records, 'w', encoding='utf-8') as file:
        for seed in seeds:
            file.write(json.dumps({'route': 'd3first', 'seed': seed, 'rooms': [{'seed': 7}]}) + '\n')
            (replays / f'{seed:08d}-win.tfreplay').write_text(f'game {seed}')
    meta = {'provenance': {'route': 'd3first', 'power_on': {'name': 'LINK'}},
            'batches': [{'first_seed': min(seeds), 'runs': len(seeds), 'finished': True}],
            'manifest': {'arguments': {'replays': str(replays), 'runs': len(seeds)}}}
    Path(f'{records}.meta.json').write_text(json.dumps(meta), encoding='utf-8')
    return records


def test_only_the_training_seeds_are_kept_and_the_set_reads_as_any(tmp_path):
    official, runoff = chain(tmp_path / 'a', [998, 1000, 0, 999, 4999]), chain(tmp_path / 'b', [5001, 5000])
    assert training_set.main([str(official), str(runoff), '--out', str(tmp_path / 'set')]) == 0
    files = SetFiles(tmp_path / 'set' / 'route-po.jsonl')
    assert [run['seed'] for run in files.runs()] == [0, 998, 999]
    lines = official.read_text().splitlines()
    assert files.records.read_text().splitlines() == [lines[2], lines[0], lines[3]]
    assert files.replay(998).read_text() == 'game 998' and len(list(files.replays.iterdir())) == 3
    assert files.meta['batches'] == [{'first_seed': 0, 'runs': 1, 'finished': True},
                                     {'first_seed': 998, 'runs': 2, 'finished': True}]
    assert files.meta['subset']['of'] == str(official) and files.meta['subset']['seeds'] == [[0, 0], [998, 999]]
    assert files.meta['provenance'] == {'route': 'd3first', 'power_on': {'name': 'LINK'}}
    # The second set shares the first one's name: its first seed tells them apart.
    assert [run['seed'] for run in SetFiles(tmp_path / 'set' / 'route-po-5000.jsonl').runs()] == [5000, 5001]


def test_a_landed_versions_set_finds_its_replays_once_its_worktree_is_gone(tmp_path):
    """The store files a set as ``1000/chains/<stem>.jsonl`` beside ``1000/<stem>/``; its manifest still names the landing
    worktree's folder."""
    records = chain(tmp_path / '1000' / 'chains', [3, 4])
    (tmp_path / '1000' / 'chains' / 'route-po-replays').rename(tmp_path / '1000' / 'route-po')
    assert SetFiles(records).replay(3).read_text() == 'game 3'


def test_measured_seeds_are_refused(tmp_path, capsys):
    held = chain(tmp_path / 'held', [2500, 2501])
    with pytest.raises(SystemExit, match='no game on a training seed'):
        training_set.main([str(held), '--out', str(tmp_path / 'none')])
    for span in ('0-1000', '1300-2299', '4999-6000', '42500-43000', '40000-45000'):
        with pytest.raises(SystemExit):
            training_set.main([str(held), '--out', str(tmp_path / 'x'), '--seeds', span])
        assert 'seeds 0-999, 5000-42999 and 45000 up only' in capsys.readouterr().err
    mixed = chain(tmp_path / 'mixed', [1, 2, 6000])
    assert training_set.main([str(mixed), '--out', str(tmp_path / 'some'), '--seeds', '2-900']) == 0
    assert [run['seed'] for run in SetFiles(tmp_path / 'some' / 'route-po.jsonl').runs()] == [2]
    # 2.0.6.1's second official set: its first 500 games teach, the others are the next version's measurement.
    second = chain(tmp_path / 'second', [42500, 42999, 43000, 44999])
    assert training_set.main([str(second), '--out', str(tmp_path / 'taught')]) == 0
    assert [run['seed'] for run in SetFiles(tmp_path / 'taught' / 'route-po.jsonl').runs()] == [42500, 42999]

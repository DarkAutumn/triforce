"""Stage 2's tools (round 40, docs/lab.md "Stage 2: one network from its teachers"): the recorder's named teachers and
its refusal of a network reading a block whose switch is off (``scripts/experiments/r36_merge_record.py``), and the
imitation's hit loss, its refusal, its round-38 defaults (``scripts/experiments/r36_merge_distill.py``)."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from triforce import manifest, nets, paths, registry, store
from triforce.lab import groups
from triforce.lab.recipe import create_network
from triforce.observation import observation_space
from triforce.specialist import load_specialist

ROOT = Path(__file__).resolve().parents[1]
GENERATION = {'tokens': ['type', 'features', 'rel', 'threat', 'chase'], 'feed': True, 'hidden_dim': 256}
SMALL = {'tokens': ['type', 'features', 'rel', 'threat', 'chase'], 'feed': True, 'hidden_dim': 32, 'depth': 1,
         'd_model': 16, 'layers': 1, 'link_out': 16, 'hit_dim': 32, 'hit_depth': 1}


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / 'experiments' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def recorder():
    return _script('r36_merge_record')


@pytest.fixture(scope='module')
def distill():
    return _script('r36_merge_distill')


def test_a_group_and_a_family_name_their_teachers(recorder):
    walkers = list(groups.get('walkers').members)
    keys, yamls, chosen = recorder.requested_keys(['zol@d3first=x.yaml', 'ow-start@d3first'], ['walkers'])
    assert keys == walkers + ['ow-start@d3first'] and yamls == {'zol@d3first': 'x.yaml'}
    assert [g.name for g in chosen] == ['walkers']
    named = recorder.named_teachers(keys, ['ow-start=ow-start/R1'], ['walkers=walkers/R2'])
    assert named == {**{k: 'walkers/R2' for k in walkers}, 'ow-start@d3first': 'ow-start/R1'}
    # by key or by family: the same
    assert recorder.named_teachers(['zol@d3first'], ['zol@d3first=a/b'], []) == {'zol@d3first': 'a/b'}
    # 2.0.6.0: darknut's group records the Olive Garden by its own key, or is refused.
    with pytest.raises(SystemExit, match=r'darknut@d3first\[5x05\] is another teacher'):
        recorder.requested_keys([], ['darknut'])
    keys, _, _ = recorder.requested_keys([], ['darknut', 'darknut-5x05'])
    assert keys == ['darknut@d3first', 'darknut@d3first[5x05]']


def test_a_missing_or_doubled_teacher_is_an_error(recorder):
    with pytest.raises(SystemExit, match='no teacher named for'):
        recorder.named_teachers(['zol@d3first', 'darknut@d3first'], ['zol=zol/R'], [])
    with pytest.raises(SystemExit, match='already has the teacher'):
        recorder.named_teachers(['zol@d3first'], ['zol=zol/R'], ['walkers=walkers/R'])
    with pytest.raises(SystemExit, match='none of the recorded keys'):
        recorder.named_teachers(['zol@d3first'], ['darknut=darknut/R'], [])
    with pytest.raises(SystemExit, match='no member of others'):
        recorder.named_teachers(['zol@d3first'], [], ['others=x/R'])
    assert recorder.named_teachers(['zol@d3first'], [], []) == {}      # none named: the team's (round 38)


def test_a_teachers_team_names_every_key_no_flag_names(recorder, monkeypatch):
    """2.0.5.0: ``--teacher-team genN-teachers`` records what the teachers' team plays, a room slot's key by its own
    slot (Wallmaster's two rooms), a ``--teacher`` still over it; a key the team has no slot for is an error."""
    slots = {'zol@d3first': {'run': 'gen5-walkers/r1'}, 'wallmaster@d3first[7x0d]': {'run': 'gen5-wallmaster-7x0d/r1'},
             'wallmaster@d3first[1x45]': {'run': 'gen5-wallmaster-1x45/r1'}}
    monkeypatch.setattr(store, 'effective_team', lambda spec: {'slots': slots})
    keys = ['zol@d3first', 'wallmaster@d3first[7x0d]', 'wallmaster@d3first[1x45]']
    assert recorder.named_teachers(keys, [], [], 'gen5-teachers') == {k: slots[k]['run'] for k in keys}
    named = recorder.named_teachers(keys, ['wallmaster@d3first[1x45]=gen5-wallmaster-1x45/r1-it000100'], [], 'T')
    assert named['wallmaster@d3first[1x45]'] == 'gen5-wallmaster-1x45/r1-it000100'
    with pytest.raises(SystemExit, match=r"no slot for \['darknut@d3first'\]"):
        recorder.named_teachers(['zol@d3first', 'darknut@d3first'], [], [], 'gen5-teachers')


def test_a_network_reading_a_block_whose_switch_is_off_is_named(recorder):
    task = load_specialist('zol')
    off = task.replace(obs={**task.to_dict()['obs'], 'threat': False, 'chase': False})
    on = task.replace(obs={**task.to_dict()['obs'], 'threat': True, 'chase': True})
    student = create_network('hitnet', GENERATION)
    assert recorder.switches_off(student, off) == ['obs.threat (entity_threat)',
                                                   'obs.chase (chase, entity_chase)']
    assert not recorder.switches_off(student, on)
    today = create_network(nets.ZELDA, {})          # today's networks read neither block: any task
    assert not recorder.switches_off(today, off) and not recorder.switches_off(today, on)


def test_the_generation_network_has_its_pinned_size():
    # Schema 11: link 96, chase 8 wide. Schema 12: entity features 40, room_state 91 wide. Schema 13: room_state 92.
    # Schema 14 (docs/bomb-proximity.md): entity features 41, link 104: 7,296 more.
    assert create_network('hitnet', GENERATION).parameter_count() == 1_621_124


def _recording(out: Path, key: str, shards: int, envs: int, obs_on: bool, seed: int, tried: int = 3,
               split: bool = False):
    """A recording in ``r36_merge_record.py``'s layout: rows from ``observation_space`` (no entity in any slot), every
    action legal, the teacher's joint log-probs random, hit labels with ``tried`` candidates."""
    rng = np.random.default_rng(seed)
    space = observation_space()
    folder = out / key / 'resets'
    folder.mkdir(parents=True)
    rows = envs * 512
    for shard in range(shards):
        arrays = {}
        for name, box in space.spaces.items():
            if name == 'action_mask':
                continue
            if np.issubdtype(box.dtype, np.integer):
                value = rng.integers(0, 3, (rows, *box.shape)).astype(box.dtype)
            else:
                value = rng.random((rows, *box.shape)).astype(box.dtype) * 0.1
            arrays[f'obs/{name}'] = value
        arrays['obs/entity_features'][..., 0] = 0.0
        joint = torch.log_softmax(torch.from_numpy(rng.normal(size=(rows, 352)) * 2), -1).numpy().astype(np.float32)
        actions = np.stack([rng.integers(0, 11, rows), rng.integers(0, 8, rows), rng.integers(0, 4, rows)], 1)
        tried_actions = np.stack([rng.integers(0, 11, (rows, tried)), rng.integers(0, 8, (rows, tried)),
                                  rng.integers(0, 4, (rows, tried))], -1)
        arrays.update(action_mask=np.ones((rows, 143), bool), action=actions, teacher_joint=joint,
                      teacher_value=rng.normal(size=rows).astype(np.float32), family=np.zeros(rows, np.int64),
                      health_lost=(rng.random(rows) < 0.1).astype(np.float32), hits=np.zeros(rows, np.int64),
                      blocked=np.zeros(rows, bool), beam_lined=np.zeros(rows, np.int64),
                      tried_actions=tried_actions, tried_lost=(rng.random((rows, tried)) < 0.1).astype(np.int64),
                      tried_blocked=np.zeros((rows, tried), np.int64))
        np.savez_compressed(folder / f'shard-{shard:04d}.npz', **arrays)
    (folder / 'meta.json').write_text(json.dumps({'key': key, 'rows': rows * shards,
                                                  'obs': {'threat': obs_on, 'chase': obs_on},
                                                  'task': {'effective': {'items': {'split_swing': split}}}}))


def _args(cache: Path, **over) -> argparse.Namespace:
    # The recordings' teachers are no trained runs (no metrics): unjudged, which stage 2 refuses without the override
    # (lab.health.check_cache), so every key of the cache is allowed unless a test says otherwise.
    keys = json.loads((cache / 'cache.json').read_text())['keys'] if (cache / 'cache.json').is_file() else []
    values = dict(cache=str(cache), name='stage', run_id='s1', arch='hitnet', arch_config=json.dumps(SMALL),
                  init=None, epochs=None, batch=256, lr=None, value_coeff=0.02, aux=['hit=hit:1.0'], fraction=1.0,
                  sources=None, val_data=None, val_shards=4, edited_weight=1.0, sure_weight=None, seed=0, device='cpu',
                  allow_unhealthy_teacher=keys)
    values.update(over)
    return argparse.Namespace(**values)


def test_imitation_trains_the_hit_head_in_the_same_pass(distill, tmp_path, monkeypatch):
    monkeypatch.setenv('TRIFORCE_MODELS_DIR', str(tmp_path / 'models'))
    monkeypatch.delenv('TRIFORCE_TEAM', raising=False)
    _recording(tmp_path / 'data', 'zol@d3first', 2, 2, True, 1)
    _recording(tmp_path / 'data', 'stalfos-keese-gel@d3first', 2, 2, True, 2)
    distill.build_cache([str(tmp_path / 'data')], tmp_path / 'cache')
    meta = json.loads((tmp_path / 'cache' / 'cache.json').read_text())
    assert 'tried_lost' in meta['fields'] and 'action' in meta['fields'] and 'family' not in meta['fields']
    assert [r['obs'] for r in meta['recorded']] == [{'threat': True, 'chase': True}] * 2
    held = np.load(tmp_path / 'cache' / 'held.npy')
    assert held.sum() == 4 * 512            # the last env of each of the 4 rollouts
    distill.train(_args(tmp_path / 'cache', epochs=2))
    run = tmp_path / 'models' / 'stage' / 's1'
    record = json.loads((run / 'distill.json').read_text())
    assert record['args']['lr'] == distill.FIRST['lr']
    first, last = record['history']
    assert 'train_aux_hit' in first and 'aux_hit' in last['val'] and 'aux_hit_pr_judged' in last['val']
    assert last['train_kl'] < first['train_kl']
    network, _ = registry.load_model(run)
    assert nets.arch_of(network.config.to_dict()) == 'hitnet' and network.config['feed']
    # a second pass from it takes round 38's later defaults (5 epochs at 3e-4)
    distill.train(_args(tmp_path / 'cache', run_id='s2', init=str(run), arch='zelda', arch_config='{}'))
    second = json.loads((tmp_path / 'models' / 'stage' / 's2' / 'distill.json').read_text())
    assert (second['args']['epochs'], second['args']['lr']) == (distill.LATER['epochs'], distill.LATER['lr'])
    assert second['init']['sha1'] == registry.checkpoint_sha1(run)


@pytest.mark.parametrize('column, dtype', [('spoil_vetoed', np.int32), ('hit_mass', np.float16)])
def test_the_rows_an_aid_edited_weigh_more_in_the_policy_term(distill, tmp_path, monkeypatch, column, dtype):
    monkeypatch.setenv('TRIFORCE_MODELS_DIR', str(tmp_path / 'models'))
    monkeypatch.delenv('TRIFORCE_TEAM', raising=False)
    _recording(tmp_path / 'data', 'zol@d3first', 2, 2, True, 1)
    _recording(tmp_path / 'more', 'zol@d3first', 1, 2, True, 2)      # made without the aid: none of its rows edited
    distill.build_cache([str(tmp_path / 'data')], tmp_path / 'plain')
    with pytest.raises(SystemExit, match='no row to train on was edited'):
        distill.train(_args(tmp_path / 'plain', epochs=1, edited_weight=10.0))
    # The aid's column, and on its rows (one in 32) a label of their own: nearly all of it on one action.
    label = torch.log_softmax(8.0 * torch.nn.functional.one_hot(torch.tensor(5), 352).float(), -1).numpy()
    for path in (tmp_path / 'data').glob('*/*/shard-*.npz'):
        arrays = dict(np.load(path))
        arrays[column] = (np.arange(len(arrays['teacher_joint'])) % 32 == 0).astype(dtype)
        arrays['teacher_joint'][::32] = label
        np.savez_compressed(path, **arrays)
    distill.build_cache([str(tmp_path / 'data'), str(tmp_path / 'more')], tmp_path / 'aided')
    data = distill.Data(tmp_path / 'aided')
    assert not data.edited[data.data == data.meta['data'].index('more')].any() and data.edited.sum() == 4 * 512 * 2 // 64
    rows = np.flatnonzero(~data.held)
    weights = distill.edited_weights(data, rows, 30.0)
    assert weights[rows].mean() == pytest.approx(1.0) and weights[0] / weights[1] == pytest.approx(30.0)
    assert distill.edited_weights(data, rows, 1.0) is None
    data.edited[0] = 2                  # its teacher was sure of what was refused
    assert distill.edited_weights(data, rows, 1.0, 5.0)[[0, 1, 32]] / weights[1] == pytest.approx(
        np.array([5.0, 1.0, 1.0]) * distill.edited_weights(data, rows, 1.0, 5.0)[1] / weights[1])
    with pytest.raises(SystemExit, match='above 0'):
        distill.edited_weights(data, rows, 0.0)
    found = {}
    for run_id, weight in (('plain', 1.0), ('weighted', 30.0)):
        distill.train(_args(tmp_path / 'aided', run_id=run_id, epochs=2, edited_weight=weight))
        record = json.loads((tmp_path / 'models' / 'stage' / run_id / 'distill.json').read_text())
        assert record['args']['edited_weight'] == weight
        found[run_id] = record['history'][-1]['val_edited']
        assert set(found[run_id]) == {'total', 'zol@d3first'} and found[run_id]['total']['rows'] == 2 * 512 // 32
    assert found['weighted']['total']['kl'] < found['plain']['total']['kl']


def test_a_student_of_recordings_offering_the_split_swing_is_stamped_and_plays_a_split_task(distill, tmp_path,
                                                                                            monkeypatch):
    """2.0.5.0 (action schema 5): a family with ``items: {split_swing: true}`` refuses a network never trained with
    the split offered (``registry.check_split``), so the student of such recordings is stamped; one of none is not,
    and a later pass from a stamped network stays stamped."""
    monkeypatch.setenv('TRIFORCE_MODELS_DIR', str(tmp_path / 'models'))
    monkeypatch.delenv('TRIFORCE_TEAM', raising=False)
    _recording(tmp_path / 'plain', 'zol@d3first', 1, 2, True, 1)
    _recording(tmp_path / 'split', 'zol@d3first', 1, 2, True, 1, split=True)
    for name in ('plain', 'split'):
        distill.build_cache([str(tmp_path / name)], tmp_path / f'cache-{name}')
    assert [r['split_swing'] for r in json.loads((tmp_path / 'cache-split' / 'cache.json').read_text())['recorded']] \
        == [True]
    distill.train(_args(tmp_path / 'cache-plain', run_id='plain', epochs=1))
    distill.train(_args(tmp_path / 'cache-split', run_id='split', epochs=1))
    stamps = {run: registry.load_checkpoint(tmp_path / 'models' / 'stage' / run / registry.CHECKPOINT_NAME)
              for run in ('plain', 'split')}
    task = load_specialist('specialists/d3first/zol.yaml')
    assert registry.split_on(task)
    assert registry.split_problem(stamps['plain'], task) and registry.split_problem(stamps['split'], task) is None
    distill.train(_args(tmp_path / 'cache-plain', run_id='later', init=str(tmp_path / 'models' / 'stage' / 'split'),
                        epochs=1))
    later = registry.load_checkpoint(tmp_path / 'models' / 'stage' / 'later' / registry.CHECKPOINT_NAME)
    assert later['split_swing'] and later['action_schema_version'] == 5


def test_imitation_refuses_a_student_reading_blocks_recorded_off(distill, tmp_path, monkeypatch):
    monkeypatch.setenv('TRIFORCE_MODELS_DIR', str(tmp_path / 'models'))
    _recording(tmp_path / 'data', 'zol@d3first', 1, 2, False, 1)
    distill.build_cache([str(tmp_path / 'data')], tmp_path / 'cache')
    with pytest.raises(SystemExit, match=r'data/zol@d3first/resets obs.threat'):
        distill.train(_args(tmp_path / 'cache', epochs=1))
    today = {'tokens': ['type', 'features', 'rel'], 'feed': True, 'hidden_dim': 32, 'depth': 1, 'd_model': 16,
             'layers': 1, 'link_out': 16, 'hit_dim': 32, 'hit_depth': 1}
    distill.train(_args(tmp_path / 'cache', epochs=1, arch_config=json.dumps(today)))   # reads neither: trains


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """An empty store (``$TRIFORCE_SHARED``) and no models folder: the checkout plays the store."""
    root = tmp_path / 'shared'
    monkeypatch.setenv(paths.SHARED_ENV, str(root))
    monkeypatch.delenv(registry.MODELS_DIR_ENV, raising=False)
    monkeypatch.setenv(store.TEAM_ENV, 'recorded-so-it-is-restored')
    monkeypatch.delenv(store.TEAM_ENV)
    monkeypatch.setattr(paths, 'legacy_models_dir', lambda: tmp_path / 'no-models')
    monkeypatch.setattr(store, '_TEAMS', {})
    monkeypatch.setattr(store, '_VIEWS', {})
    store.init()
    yield root
    store.make_writable(root)


def test_imitation_files_its_run_in_the_store_sealed_with_its_parent_and_data(distill, shared, tmp_path):
    """Stage52: in a checkout that plays the store the student is a store run (as `lab.train --team` makes one):
    origin `distill`, its data the cache and the recordings with their teachers, sealed after the last epoch; a
    second pass names the first as its parent; a run id the store has is refused before anything trains."""
    _recording(tmp_path / 'data', 'zol@d3first', 1, 2, True, 1)
    meta = tmp_path / 'data' / 'zol@d3first' / 'resets' / 'meta.json'
    meta.write_text(json.dumps({**json.loads(meta.read_text()), 'teacher': 'gen1-walkers/s1'}))
    distill.build_cache([str(tmp_path / 'data')], tmp_path / 'cache')
    distill.train(_args(tmp_path / 'cache', name='gen1-one', run_id='im', epochs=1))
    first = store.get_run(store.Run('gen1-one', 'im'))
    assert first['status'] == store.SEALED and first['origin'] == 'distill' and first['parent'] is None
    data, = json.loads(first['data'])
    assert data['cache'] == str((tmp_path / 'cache').resolve()) and data['teachers'] == ['gen1-walkers/s1']
    assert data['from'] == [str((tmp_path / 'data').resolve())] and data['rows'] == 2 * 512
    assert data['cache_json_sha256'] == manifest.file_sha256(tmp_path / 'cache' / 'cache.json')
    assert (data['train_rows'], data['sources'], data['fraction']) == (512, None, 1.0)
    assert json.loads((Path(first['path']) / 'distill.json').read_text())['status'] == 'completed'
    assert first['sha1'] == registry.checkpoint_sha1(Path(first['path']) / 'ckpt.pt')
    distill.train(_args(tmp_path / 'cache', name='gen1-one', run_id='c1', init='gen1-one/im', epochs=1))
    assert store.get_run(store.Run('gen1-one', 'c1'))['parent'] == 'gen1-one/im'
    with pytest.raises(store.StoreError, match='gen1-one/im exists in the store'):
        distill.train(_args(tmp_path / 'cache', name='gen1-one', run_id='im', epochs=1))


def test_a_cache_built_from_relative_paths_records_them_resolved(distill, tmp_path, monkeypatch):
    """``from``: the data dirs as the cache's build resolved them (a train from another worktree resolved them
    against its own cwd, naming folders that never existed)."""
    _recording(tmp_path / 'data', 'zol@d3first', 1, 2, True, 1)
    monkeypatch.chdir(tmp_path)
    distill.build_cache(['data'], tmp_path / 'cache')
    assert json.loads((tmp_path / 'cache' / 'cache.json').read_text())['from'] == [str((tmp_path / 'data').resolve())]


def test_imitation_from_a_numbered_checkpoint_records_that_files_hash_and_only_the_sources_trained(
        distill, shared, tmp_path):
    """``--init RUN/checkpoints/itNNNNNN``: the store's parent is the run and its ``parent_sha1`` the file loaded,
    not the run's sealed final; with ``--sources`` the provenance lists only those sources' teachers."""
    _recording(tmp_path / 'data', 'zol@d3first', 1, 2, True, 1)
    meta = tmp_path / 'data' / 'zol@d3first' / 'resets' / 'meta.json'
    meta.write_text(json.dumps({**json.loads(meta.read_text()), 'teacher': 'gen1-walkers/s1'}))
    distill.build_cache([str(tmp_path / 'data')], tmp_path / 'cache')
    parent = store.allocate_run('gen1-one', 'p')
    network = create_network('hitnet', SMALL)
    registry.save_checkpoint('gen1-one', 'p', network, iterations=1, root=paths.runs_dir())
    numbered = registry.snapshot_checkpoint(parent.path, 1) / registry.CHECKPOINT_NAME
    with torch.no_grad():
        next(network.parameters()).add_(1.0)
    registry.save_checkpoint('gen1-one', 'p', network, iterations=2, root=paths.runs_dir())
    sealed = store.seal_run(parent)
    assert sealed['sha1'] != registry.checkpoint_sha1(numbered)
    distill.train(_args(tmp_path / 'cache', name='gen1-one', run_id='c1', init=str(numbered), epochs=1))
    row = store.get_run(store.Run('gen1-one', 'c1'))
    assert row['parent'] == 'gen1-one/p' and row['parent_sha1'] == registry.checkpoint_sha1(numbered)
    distill.train(_args(tmp_path / 'cache', name='gen1-one', run_id='c2', epochs=1, sources=['entries', 'resets']))
    assert json.loads(store.get_run(store.Run('gen1-one', 'c2'))['data'])[0]['teachers'] == ['gen1-walkers/s1']
    with pytest.raises(SystemExit, match='make no batch'):
        distill.train(_args(tmp_path / 'cache', name='gen1-one', run_id='c3', epochs=1, sources=['entries']))
    assert store.run_row(store.Run('gen1-one', 'c3')) is None          # refused before the store had it


def test_a_run_whose_rows_make_no_batch_is_refused_before_the_store_has_it(distill, shared, tmp_path):
    """Fewer train rows than ``--batch`` (a small ``--fraction``, a narrow ``--sources``): no step would train, and the
    run sealed an untrained network as a distill run; refused before it is allocated."""
    _recording(tmp_path / 'data', 'zol@d3first', 1, 2, True, 1)
    distill.build_cache([str(tmp_path / 'data')], tmp_path / 'cache')
    with pytest.raises(SystemExit, match='512 train rows make no batch of --batch 1024'):
        distill.train(_args(tmp_path / 'cache', name='gen1-one', run_id='few', epochs=1, batch=1024))
    assert store.run_row(store.Run('gen1-one', 'few')) is None


@pytest.mark.parametrize('stop_at', [1, 2])
def test_a_stopped_imitation_is_sealed_as_its_last_epoch_left_it_or_removed(distill, shared, tmp_path, monkeypatch,
                                                                            stop_at):
    """SIGTERM (the queue's ``--timeout``) during epoch ``stop_at`` of 3: after a finished epoch the run is sealed
    with that epoch's network, ``distill.json`` saying ``stopped`` and the epochs trained; before any, the open run
    is removed and the same command starts it again (it was stranded open, its run id taken)."""
    _recording(tmp_path / 'data', 'zol@d3first', 1, 2, True, 1)
    distill.build_cache([str(tmp_path / 'data')], tmp_path / 'cache')
    evaluate, calls = distill.evaluate, []

    def stopping(*args, **kwargs):
        calls.append(1)
        if len(calls) == stop_at:
            raise KeyboardInterrupt('signal 15')
        return evaluate(*args, **kwargs)
    monkeypatch.setattr(distill, 'evaluate', stopping)
    with pytest.raises(KeyboardInterrupt):
        distill.train(_args(tmp_path / 'cache', name='gen1-one', run_id='cut', epochs=3))
    run = store.Run('gen1-one', 'cut')
    if stop_at == 1:
        assert store.run_row(run) is None and not run.path.exists()
        monkeypatch.setattr(distill, 'evaluate', evaluate)
        distill.train(_args(tmp_path / 'cache', name='gen1-one', run_id='cut', epochs=1))
        assert store.get_run(run)['status'] == store.SEALED
        return
    row = store.get_run(run)
    assert row['status'] == store.SEALED and row['sha1'] == registry.checkpoint_sha1(run.path / 'ckpt.pt')
    record = json.loads((run.path / 'distill.json').read_text())
    assert record['status'] == 'stopped' and [h['epoch'] for h in record['history']] == [1]
    assert record['stopped'] == {'epochs': 1, 'of': 3, 'error': 'KeyboardInterrupt: signal 15'}
    assert registry.load_checkpoint(run.path)['iterations'] == 1


def test_a_named_team_sends_the_run_to_the_store_beside_a_models_folder(distill, shared, tmp_path, monkeypatch):
    """``$TRIFORCE_TEAM`` makes ``registry.models_root`` a read-only team view even where ``<repo>/models`` exists:
    the run is then the store's (``registry.team_in_use``), never written into the view."""
    monkeypatch.setattr(paths, 'legacy_models_dir', lambda: tmp_path)          # a models folder exists
    assert not distill.plays_store()
    monkeypatch.setattr(registry, 'team_in_use', lambda root=None: {'name': 't'})
    assert distill.plays_store()


def test_one_network_in_every_slot_of_the_generation():
    """`r52_one_team.py`: `current+@GROUP=RUN` for every group, which sets both slots of every family of the route, or
    for a room teacher (2.0.5.0: Wallmaster's 7x0d and 1x45; 2.0.6.0: the Olive Garden) its room's slot."""
    spec = _script('r52_one_team').one_team('gen1-one/im256')
    base, overrides = store.parse_team_spec(spec)
    assert base == 'current' and {value for _, value in overrides} == {'gen1-one/im256'}
    slots = {slot for key, _ in overrides for slot in store.group_slots(key[1:])}
    members = [key for group in groups.load().values() for key in group.members]
    rooms = {m for m in members if groups.member_room(m)}
    assert rooms == {'wallmaster@d3first[7x0d]', 'wallmaster@d3first[1x45]', 'darknut@d3first[5x05]',
                     'goriya@d3first[7x1b]'}
    assert slots == rooms | {store.slot_key(registry.split_policy(m)[0], 'd3first', late)
                             for m in members if m not in rooms for late in (False, True)}

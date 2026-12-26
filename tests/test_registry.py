"""Model registry: checkpoint round trip, schema checks, promotion."""

import math
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

import triforce
from triforce import _native, convert, nets, registry
from triforce.evaluate import evaluate_specialist
from triforce.model import NOISE_SIZE, ModelConfig, ZeldaPolicy, layer_init, obs_spec_from_space, policy_spec, \
    widen_policy
from triforce.observation import observation_space
from triforce.ppo import PPO, Collector, PPOConfig

from . import synthetic
from .conftest import seeded_network


def _trained(seed=0):
    torch.manual_seed(seed)
    network = ZeldaPolicy(synthetic.observation_space(), ModelConfig(hidden_dim=32, grid_channels=(4, 4, 4)))
    collector = Collector(synthetic.ListPool(synthetic.BanditEnv, 1), 32, 0.99, 0.95)
    collector.collect(network, 'cpu')
    ppo = PPO(PPOConfig(num_epochs=1))
    ppo.optimize(network, collector.buffer)
    return network, ppo.optimizer


def test_checkpoint_round_trip_restores_model_and_optimizer(tmp_path):
    network, optimizer = _trained()
    path = registry.save_checkpoint('d1-test', 'run-a', network, optimizer, iterations=3, steps=96,
                                    metrics={'success_rate': 0.5}, root=tmp_path)
    assert path == tmp_path / 'd1-test' / 'run-a' / 'ckpt.pt'

    loaded, checkpoint = registry.load_model(path.parent)
    assert checkpoint['specialist'] == 'd1-test' and checkpoint['iterations'] == 3 and checkpoint['steps'] == 96
    assert checkpoint['metrics'] == {'success_rate': 0.5}
    assert loaded.config.grid_channels == (4, 4, 4)
    obs = synthetic.random_observation(np.random.default_rng(0))
    actions = torch.as_tensor([[0, 2, 1]])
    with torch.no_grad():
        assert torch.equal(network.evaluate(obs, actions=actions).log_prob,
                           loaded.evaluate(obs, actions=actions).log_prob)

    ppo = PPO(PPOConfig(), optimizer_state=checkpoint['optimizer'])
    restored = ppo.setup_optimizer(loaded)
    original = optimizer.state_dict()['state']
    for param_id, state in restored.state_dict()['state'].items():
        assert torch.equal(state['exp_avg'], original[param_id]['exp_avg'])


def _native_layout() -> dict:
    return {key: {'shape': list(space['shape']), 'vocab': space['vocab']} for key, space in _native.OBS_SPEC.items()}


def _load_without_the_qr(monkeypatch, path, **options):
    """(the network ``load_model`` gives, torch's generator after it) from seed 2, with the QR refused."""
    def refused(*_args, **_kwargs):
        raise AssertionError("a load orthogonalized weights that the checkpoint replaces")
    torch.manual_seed(2)
    with monkeypatch.context() as patch:
        patch.setattr(torch.linalg, 'qr', refused)
        loaded, _ = registry.load_model(path, **options)
    return loaded, torch.get_rng_state()


def _same_weights(a, b) -> bool:
    a, b = a.state_dict(), b.state_dict()
    return a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)


@pytest.mark.parametrize('arch', ['zelda', 'hitnet', 'gru', 'roomheads', 'hitshift'])
def test_a_loaded_network_skips_the_orthogonalization_and_nothing_else_changes(tmp_path, monkeypatch, arch):
    """``load_model`` builds the network without ``layer_init``'s QR, which ran on every core for weights the checkpoint
    replaces. The loaded weights are the checkpoint's, torch's generator stands where building the network the plain way
    leaves it (a training draws from it after a load), and a layer made afterwards is orthogonal again."""
    settings = {'hidden_dim': 64}
    if arch == 'hitshift':      # built of two other networks
        settings = {'policy': nets.create('zelda', _native_layout(), **settings).config.to_dict(),
                    'hitnet': nets.create('hitnet', _native_layout(), hit='joint', **settings).config.to_dict()}
    torch.manual_seed(1)
    network = nets.create(arch, _native_layout(), **settings)
    path = registry.save_checkpoint('d1-test', arch, network, root=tmp_path)
    torch.manual_seed(2)
    nets.create(arch, _native_layout(), **settings)
    plain = torch.get_rng_state()
    loaded, generator = _load_without_the_qr(monkeypatch, path)
    assert _same_weights(network, loaded) and torch.equal(generator, plain)
    weight = layer_init(torch.nn.Linear(16, 16)).weight.detach()
    assert torch.allclose(weight @ weight.T, 2.0 * torch.eye(16), atol=1e-5)


def test_a_widened_load_skips_the_orthogonalization_too(tmp_path, monkeypatch):
    full = _native_layout()
    small = {key: space for key, space in full.items() if key != 'target'}
    torch.manual_seed(1)
    network = nets.create('zelda', small, hidden_dim=64)
    path = registry.save_checkpoint('d1-test', 'small', network, root=tmp_path)
    torch.manual_seed(2)
    nets.create('zelda', small, hidden_dim=64)
    nets.create('zelda', full, hidden_dim=64)
    plain = torch.get_rng_state()
    loaded, generator = _load_without_the_qr(monkeypatch, path, obs_spec=full)
    wide = widen_policy(network, full)
    assert loaded.config.obs_spec == wide.config.obs_spec != network.config.obs_spec
    assert _same_weights(wide, loaded) and torch.equal(generator, plain)


@pytest.mark.parametrize('key, words', [('obs_schema_version', 'observation schema'),
                                        ('action_schema_version', 'action schema')])
def test_schema_mismatch_raises(tmp_path, key, words):
    network, _ = _trained()
    path = registry.save_checkpoint('d1-test', 'old', network, root=tmp_path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint[key] += 2            # the next number up is the wand's, a 100% network's
    torch.save(checkpoint, path)
    with pytest.raises(registry.SchemaMismatchError, match=f"can't load this model: {words}"):
        registry.load_checkpoint(path)
    with pytest.raises(registry.SchemaMismatchError):
        registry.promote('d1-test', 'old', root=tmp_path)
    assert registry.load_checkpoint(path, check_schema=False)[key] == checkpoint[key]


SMALL = dict(hidden_dim=32, entity_d_model=32, entity_ff_dim=32, grid_out_dim=32)


def _older_checkpoint(tmp_path, edit=None, schema=None):
    """A checkpoint saved as observation schema ``schema`` (default the oldest this code reads): the current layout
    without ``target`` (``edit`` changes the spec)."""
    spec = obs_spec_from_space(observation_space())
    del spec['target']
    if edit:
        edit(spec)
    network = seeded_network(1, ModelConfig(obs_spec=spec, **SMALL))
    path = registry.save_checkpoint('ow-start', 'older', network, root=tmp_path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint['obs_schema_version'] = registry.OLDEST_OBS_SCHEMA if schema is None else schema
    checkpoint['model_config']['grid_encoder'] = 'conv'     # every checkpoint saved before r56 carries it
    torch.save(checkpoint, path)
    return path


def test_a_pre_r56_checkpoint_loads_and_another_grid_encoder_does_not(tmp_path):
    path = _older_checkpoint(tmp_path)
    network, checkpoint = registry.load_model(path)
    assert checkpoint['model_config']['grid_encoder'] == 'conv' and network.config.obs_spec
    checkpoint['model_config']['grid_encoder'] = 'linear'
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="grid_encoder 'linear' is not supported"):
        registry.load_model(path)


@pytest.mark.parametrize('schema, generation', [(10, '2.0.1.x'), (11, '2.0.2.x'), (12, '2.0.3.x'),
                                                (13, '2.0.4.x and 2.0.5.x')])
def test_an_earlier_generations_checkpoint_is_refused(tmp_path, schema, generation):
    """A schema that changes what a column means reads no older one. Schema 11 (2.0.2.0, docs/observation-2.0.2.0.md:
    the rupees read the purse, the Goriyas' throw columns no hidden timer) refused every 2.0.1.x network (schema 10);
    schema 12 (2.0.3.0, the same document's "2.0.3.0 (schema 12)": ``ringleader`` removed, the positions, facings and
    forecasts of objects not drawn, the frame phase outside Ganon's room, ``entity_threat``'s ``bomb_carrier``)
    refuses every 2.0.2.x network (schema 11) too; schema 13 (2.0.4.0, docs/observation-2.0.4.0.md: the blue Wizzrobe's
    lane, the fireballs' and Patra's orbiters' velocities, a flashing monster's ``harms``) every 2.0.3.x network
    (schema 12); schema 14 (2.0.6.0, docs/bomb-proximity.md: ``entity_features`` and ``link`` wider) every 2.0.4.x and
    2.0.5.x network (schema 13), by name, never misread, and ``convert-model`` widens none of them (a fresh generation
    retrains)."""
    assert registry.obs_schema_version() == 14 and registry.OLDEST_OBS_SCHEMA == 14
    path = _older_checkpoint(tmp_path, schema=schema)
    match = f"observation schema {schema}, this code reads schemas 14 to 14"
    with pytest.raises(registry.SchemaMismatchError, match=match) as error:
        registry.load_model(path)
    assert 'convert-model' not in str(error.value), f"a {generation} network is retrained, not widened"
    checkpoint = registry.load_checkpoint(path, check_schema=False)
    with pytest.raises(convert.ConvertError, match=f'obs_schema_version {schema} != {convert.SOURCE_OBS_SCHEMA}'):
        convert.check_source(checkpoint)


def test_older_schema_subset_checkpoint_reads_only_its_own_keys(tmp_path, states_dir):
    # A checkpoint of the oldest schema read whose layout lacks a key (`target`) reads only its own keys.
    network, checkpoint = registry.load_model(_older_checkpoint(tmp_path))
    assert checkpoint['obs_schema_version'] == 14 and 'target' not in network.config.obs_spec
    # Eagerly on current observations: the target block is ignored.
    space = observation_space()
    space.seed(0)
    obs = {key: np.stack([space[key].sample() for _ in range(3)]) for key in space}
    obs['action_mask'][:] = True
    actions = torch.as_tensor([[0, 2, 1]] * 3)
    with torch.no_grad():
        before = network.evaluate(obs, actions=actions).log_prob
        obs['target'] = -obs['target'] + 0.5
        assert torch.equal(before, network.evaluate(obs, actions=actions).log_prob)
    # Through the native eval pool (PoolInference / RolloutPolicy over current rows).
    config = _native.SpecialistConfig.load('ow-start').replace(start_states=['start'], max_steps=5)
    result = evaluate_specialist(config, tmp_path / 'ow-start' / 'older', episodes_per_state=2, parallel=2,
                                 threads=1, states_dir=states_dir, clips='on')
    assert result['episodes'] == 2 and all(0 < r['steps'] <= 5 for r in result['records'])


def test_older_schema_checkpoint_trains_on_current_rows():
    """``--load`` of an older model: the rollout and update see the pool's extra keys and ignore them."""
    spec = obs_spec_from_space(synthetic.observation_space())
    del spec['objective']
    network = seeded_network(2, ModelConfig(obs_spec=spec, hidden_dim=32, grid_channels=(4, 4, 4)))
    collector = Collector(synthetic.ListPool(synthetic.BanditEnv, 2), 16, 0.99, 0.95)
    collector.collect(network, 'cpu')
    assert 'objective' in collector.buffer.observation
    buffer = collector.buffer
    rows = {key: value[:, :-1].flatten(0, 1) for key, value in buffer.observation.items()}
    mask, actions = buffer.masks[:, :-1].flatten(0, 1), buffer.actions.flatten(0, 1)
    before = {key: value.clone() for key, value in network.state_dict().items()}
    stats = PPO(PPOConfig(num_epochs=1)).optimize(network, buffer)
    assert all(math.isfinite(value) for value in stats.values() if isinstance(value, (int, float))), stats
    assert any(not torch.equal(before[key], value) for key, value in network.state_dict().items())
    with torch.no_grad():
        scored = network.evaluate(rows, mask=mask, actions=actions)
        rows['objective'] = rows['objective'] + 1          # the extra key's rows don't reach the network
        again = network.evaluate(rows, mask=mask, actions=actions)
    assert torch.equal(scored.log_prob, again.log_prob) and torch.equal(scored.value, again.value)


def _random_observations(space, rows, seed):
    space.seed(seed)
    obs = {key: np.stack([space[key].sample() for _ in range(rows)]) for key in space}
    obs['action_mask'][:] = True
    return obs


def test_widened_policy_acts_exactly_like_the_original_for_any_target(tmp_path):
    torch.manual_seed(3)
    full = obs_spec_from_space(observation_space())
    old, _ = registry.load_model(_older_checkpoint(tmp_path))
    wide, checkpoint = registry.load_model(tmp_path / 'ow-start' / 'older', obs_spec=full)
    assert 'target' not in checkpoint['model_config']['obs_spec'] and wide.config.obs_spec == policy_spec(full)
    obs = _random_observations(observation_space(), 16, 1)
    obs['target'] = np.random.default_rng(2).uniform(-1, 1, obs['target'].shape).astype(np.float32)
    noise = torch.as_tensor(np.random.default_rng(4).gumbel(size=(16, NOISE_SIZE)), dtype=torch.float32)
    with torch.no_grad():
        a, b = old.evaluate(obs, noise=noise), wide.evaluate(obs, noise=noise)
        assert torch.equal(a.actions, b.actions)
        assert torch.allclose(a.log_prob, b.log_prob, atol=1e-5) and torch.allclose(a.value, b.value, atol=1e-5)
        for x, y in zip(old(obs), wide(obs)):
            assert torch.allclose(x, y, atol=1e-5)
    # Without obs_spec (or with the checkpoint's own) nothing is widened.
    assert registry.load_model(tmp_path / 'ow-start' / 'older')[0].config.obs_spec == old.config.obs_spec
    with pytest.raises(ValueError, match="only new 1-D float vector keys"):
        widen_policy(old, {**old.config.obs_spec, 'extra': {'shape': [2, 2], 'vocab': None}})
    with pytest.raises(ValueError, match="'link'"):
        widen_policy(old, {**full, 'link': {'shape': [81], 'vocab': None}})


def test_widened_inputs_start_at_zero_and_train():
    spec = obs_spec_from_space(synthetic.observation_space())
    narrow = {k: v for k, v in spec.items() if k != 'history'}
    torch.manual_seed(0)
    network = widen_policy(ZeldaPolicy(config=ModelConfig(obs_spec=narrow, hidden_dim=32, grid_channels=(4, 4, 4))),
                           spec)
    start = network.feature_dim - sum(spec[k]['shape'][0] for k in network.vector_keys)
    for key in network.vector_keys:
        if key == 'history':
            break
        start += spec[key]['shape'][0]
    columns = slice(start, start + spec['history']['shape'][0])
    towers = [network.mlp_extractor.policy_net[0].weight, network.mlp_extractor.value_net[0].weight]
    assert all(w.requires_grad and torch.count_nonzero(w[:, columns]) == 0 for w in towers)
    collector = Collector(synthetic.ListPool(synthetic.BanditEnv, 2), 16, 0.99, 0.95)
    collector.collect(network, 'cpu')
    PPO(PPOConfig(num_epochs=1)).optimize(network, collector.buffer)
    towers = [network.mlp_extractor.policy_net[0].weight, network.mlp_extractor.value_net[0].weight]
    assert all(torch.count_nonzero(w[:, columns]) > 0 for w in towers)


@pytest.mark.parametrize('edit, match', [
    (lambda spec: spec.update(extra={'shape': [3], 'vocab': None}), "'extra' is not in the current"),
    (lambda spec: spec['link'].update(shape=[81]), "'link' is shape"),
    (lambda spec: spec['entity_types'].update(vocab=100), "'entity_types' is shape"),
])
def test_older_schema_with_a_different_layout_is_rejected(tmp_path, monkeypatch, edit, match):
    # Schema 12 reads no older schema; the layout check is for the next schema that only adds keys: one before today's.
    older = registry.OBS_SCHEMA_VERSION - 1
    monkeypatch.setattr(registry, 'OLDEST_OBS_SCHEMA', older)
    path = _older_checkpoint(tmp_path, edit, schema=older)
    with pytest.raises(registry.SchemaMismatchError, match=match):
        registry.load_checkpoint(path)
    with pytest.raises(registry.SchemaMismatchError):
        registry.promote('ow-start', 'older', root=tmp_path)


def test_promote_round_trip_and_listing(tmp_path, monkeypatch):
    network, _ = _trained()
    monkeypatch.setenv(registry.MODELS_DIR_ENV, str(tmp_path))
    assert registry.list_runs('d1-test') == []
    with pytest.raises(FileNotFoundError):
        registry.promoted_checkpoint('d1-test')

    for run_id in ('20260101-a', '20260102-b'):
        registry.save_checkpoint('d1-test', run_id, network)
    (tmp_path / 'd1-test' / 'no-ckpt').mkdir()
    assert registry.list_runs('d1-test') == ['20260101-a', '20260102-b']

    with pytest.raises(FileNotFoundError):
        registry.promote('d1-test', 'missing')
    registry.promote('d1-test', '20260101-a')
    assert registry.promoted_checkpoint('d1-test') == tmp_path / 'd1-test' / '20260101-a' / 'ckpt.pt'
    registry.promote('d1-test', '20260102-b')
    assert registry.promoted_run('d1-test') == '20260102-b'
    assert registry.list_runs('d1-test') == ['20260101-a', '20260102-b']     # 'promoted' is not a run
    # Phase X: a run promoted for one route only (promoted.<route>) plays that route; every other route, and a
    # caller naming none, keeps promoted.
    with pytest.raises(ValueError, match='unknown route'):
        registry.promote('d1-test', '20260101-a', route='no-such-route')
    pointer = registry.promote('d1-test', '20260101-a', route='clips-gauntlet')
    assert pointer == tmp_path / 'd1-test' / 'promoted.clips-gauntlet'
    assert registry.promoted_run('d1-test', route='clips-gauntlet') == '20260101-a'
    assert registry.promoted_run('d1-test', route='d2first') == '20260102-b'
    assert registry.promoted_run('d1-test') == '20260102-b'
    assert registry.route_promotions('d1-test') == {'clips-gauntlet': '20260101-a'}
    assert registry.list_runs('d1-test') == ['20260101-a', '20260102-b']


def test_models_root_prefers_the_argument_then_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv(registry.MODELS_DIR_ENV, raising=False)
    assert registry.models_root() == Path(registry.__file__).resolve().parent.parent / 'models'
    monkeypatch.setenv(registry.MODELS_DIR_ENV, str(tmp_path / 'env'))
    assert registry.models_root() == tmp_path / 'env'
    assert registry.models_root(tmp_path / 'arg') == tmp_path / 'arg'
    assert registry.checkpoint_path('goriya', 'r1') == tmp_path / 'env' / 'goriya' / 'r1' / 'ckpt.pt'


def test_promoted_run_without_a_checkpoint_is_an_error(tmp_path):
    network, _ = _trained()
    registry.save_checkpoint('d1-test', 'gone', network, root=tmp_path)
    registry.promote('d1-test', 'gone', root=tmp_path)
    (tmp_path / 'd1-test' / 'gone' / 'ckpt.pt').unlink()
    assert registry.promoted_run('d1-test', tmp_path) == 'gone'
    with pytest.raises(FileNotFoundError, match='has no checkpoint'):
        registry.promoted_checkpoint('d1-test', tmp_path)


def test_registry_cli_lists_runs_marking_the_promoted_one_and_its_act_mode(tmp_path, capsys):
    network, _ = _trained()
    registry.save_checkpoint('d1-test', 'a', network, iterations=2, steps=64, metrics={'success_rate': 0.25},
                             root=tmp_path)
    registry.save_checkpoint('d1-test', 'b', network, root=tmp_path)
    registry.main(['--models-dir', str(tmp_path), 'list', 'd1-test'])
    lines = capsys.readouterr().out.splitlines()
    assert [line[:5] for line in lines] == ['  a  ', '  b  ']
    assert all(line.endswith(f'act={registry.DEFAULT_ACT}') for line in lines)
    registry.main(['--models-dir', str(tmp_path), 'promote', 'd1-test', 'a', '--act', 'argmax'])
    assert capsys.readouterr().out.strip() == str(tmp_path / 'd1-test' / 'promoted')
    registry.main(['--models-dir', str(tmp_path), 'list', 'd1-test'])
    lines = capsys.readouterr().out.splitlines()
    assert [line[0] for line in lines] == ['*', ' ']
    assert lines[0].endswith('act=argmax') and lines[1].endswith(f'act={registry.DEFAULT_ACT}')
    assert registry.act_mode(tmp_path / 'd1-test' / 'a') == 'argmax'


def test_act_mode_belongs_to_the_weights_it_was_set_for(tmp_path):
    """F064: retraining into a run dir whose act file says argmax leaves an unmeasured checkpoint that acts by the
    default."""
    registry.save_checkpoint('d1-test', 'a', _trained(0)[0], root=tmp_path)
    run = tmp_path / 'd1-test' / 'a'
    registry.promote('d1-test', 'a', root=tmp_path, act='argmax')
    assert (run / 'act').read_text().split() == ['argmax', registry.checkpoint_sha1(run)]
    assert registry.act_mode(run) == 'argmax'
    registry.save_checkpoint('d1-test', 'a', _trained(1)[0], root=tmp_path)
    with pytest.warns(UserWarning, match='other weights'):
        assert registry.act_mode(run) == registry.DEFAULT_ACT
    (run / 'act').write_text('argmax\n')
    with pytest.warns(UserWarning, match='old format'):
        assert registry.act_mode(run / 'ckpt.pt') == registry.DEFAULT_ACT
    assert [p.name for p in run.iterdir() if p.name.startswith('.')] == []


def test_one_act_mode_for_the_project(tmp_path):
    """Round 23: evaluation, chains, the confirmation, a run without an act file and play all act by one rule."""
    assert registry.PLAY_ACT == registry.DEFAULT_ACT == registry.ACT_RULE == 'temperature:0.5+relax:16'
    assert registry.draws(registry.ACT_RULE)
    # Round 25: a low-health part draws only if both parts do.
    assert registry.draws(f'{registry.ACT_RULE}+low:2:temperature:0.25+relax:16')
    assert not registry.draws(f'{registry.ACT_RULE}+low:40%:escape:16')
    assert not registry.draws('argmax+low:2:sample')
    # Round 25 (the owner, Nov 16): the honest planner is a labelled act mode beside the rule, canonical, drawing,
    # and never a default.
    assert registry.PLAN_ACT == registry.parse_act(registry.PLAN_ACT) == 'temperature:0.5+relax:16+plan:16:1'
    assert registry.draws(registry.PLAN_ACT)
    assert registry.PLAN_ACT not in (registry.PLAY_ACT, registry.DEFAULT_ACT, registry.ACT_RULE)
    registry.save_checkpoint('d1-test', 'a', _trained()[0], root=tmp_path)
    run = tmp_path / 'd1-test' / 'a'
    assert not (run / 'act').exists()
    assert registry.act_mode(run) == registry.act_mode(run / 'ckpt.pt') == registry.ACT_RULE


def test_the_main_route_is_d3first_and_bare_names_stay_d2first():
    """2.0.0.0 (the owner, Nov 19: d3first becomes the main route when a golden path on it reaches the ending): the
    tools play d3first when no route is named; the engine's route of bare start-state names stays d2first."""
    from triforce import _native, eval_batch
    assert registry.MAIN_ROUTE == 'd3first'
    assert _native.DEFAULT_ROUTE == 'd2first'
    assert eval_batch.route_segments() == eval_batch.ROUTE_SEGMENTS['d3first']


def test_set_act_mode_moves_an_evaluation_of_the_other_mode_aside(tmp_path):
    """F027: after ``promote --act argmax`` no reader takes a sampled eval.json for the model's evaluation."""
    registry.save_checkpoint('d1-test', 'a', _trained()[0], root=tmp_path)
    run = tmp_path / 'd1-test' / 'a'
    (run / 'eval.json').write_text('{"deterministic": false, "success_rate": 0.5}')
    registry.set_act_mode(run, 'sample')
    assert (run / 'eval.json').is_file()
    registry.set_act_mode(run, 'argmax')
    assert not (run / 'eval.json').exists()
    assert (run / 'eval-sample.json').read_text() == '{"deterministic": false, "success_rate": 0.5}'
    (run / 'eval.json').write_text('{"act": "argmax", "deterministic": true}')
    registry.set_act_mode(run, 'argmax')
    assert (run / 'eval.json').is_file()


def test_checkpoints_load_safely_with_numpy_metrics_and_refuse_pickled_code(tmp_path):
    """F123: weights_only loads; numpy metric values are stored as plain numbers."""
    path = registry.save_checkpoint('d1-test', 'np', _trained()[0], metrics={'success_rate': np.float32(0.5),
                                                                            'episodes': np.int64(3)}, root=tmp_path)
    metrics = registry.load_checkpoint(path)['metrics']
    assert metrics == {'success_rate': 0.5, 'episodes': 3} and type(metrics['episodes']) is int

    class Payload:  # pylint: disable=too-few-public-methods
        def __reduce__(self):
            return (Path.touch, (tmp_path / 'pwned',))

    evil = tmp_path / 'evil' / 'ckpt.pt'
    evil.parent.mkdir()
    torch.save({'payload': Payload()}, evil)
    with pytest.raises(pickle.UnpicklingError, match='refusing'):
        registry.load_checkpoint(evil)
    assert not (tmp_path / 'pwned').exists()


def test_a_model_loads_by_its_schemas_and_its_version_is_provenance(tmp_path):
    """AGENTS.md "Versioning": the checkpoint's schema numbers and network architecture decide; the run's ``version``
    (which code trained it) decides nothing."""
    path = registry.save_checkpoint('d1-test', 'a', _trained()[0], root=tmp_path)
    assert registry.model_version(path) == registry.model_version(path.parent) == triforce.__version__
    registry.write_model_version(path, '1.2.9.9')                   # another version, the same schemas: loads
    registry.load_model(path)
    (path.parent / registry.VERSION_NAME).unlink()                  # none at all: loads
    assert registry.model_version(path) is None
    registry.load_model(path.parent)
    checkpoint = registry.load_checkpoint(path)
    action, obs, oldest = _native.ACTION_SCHEMA_VERSION, _native.OBS_SCHEMA_VERSION, registry.OLDEST_OBS_SCHEMA
    reads = f"this code reads schemas {_native.OLDEST_ACTION_SCHEMA} to {action}"
    for change, message in (
            ({'action_schema_version': _native.OLDEST_ACTION_SCHEMA - 1},
             f"action schema {_native.OLDEST_ACTION_SCHEMA - 1}, {reads}"),
            ({'action_schema_version': action + 2}, f"action schema {action + 2}, {reads}"),
            ({'action_schema_version': None}, f"action schema None, {reads}"),
            ({'obs_schema_version': obs + 2}, f"observation schema {obs + 2}, this code reads schemas {oldest} to "),
            # The wand's numbers on a network without its keys.
            ({'action_schema_version': action + 1, 'obs_schema_version': obs + 1},
             f"action schema {action + 1}, observation schema {obs + 1}, the magic wand's keys not in its layout"),
            ({'obs_schema_version': oldest - 1}, f"observation schema {oldest - 1}, this code reads schemas"),
            ({'model_config': {**checkpoint['model_config'], 'arch': 'nope'}}, "network architecture 'nope', this "
                                                                               "code builds \\['zelda'")):
        bad = tmp_path / 'd1-test' / 'bad' / registry.CHECKPOINT_NAME
        bad.parent.mkdir(exist_ok=True)
        torch.save({**checkpoint, **change}, bad)
        registry.write_model_version(bad)                           # this code's own version: refused all the same
        with pytest.raises(registry.SchemaMismatchError, match=f"can't load this model: {message}") as error:
            registry.load_model(bad.parent)
        assert str(error.value).startswith(f"{bad}: ")
        assert f"(trained by triforce {triforce.__version__}; models load by their schemas" in str(error.value)
    # Action schema 4 (before the split swing) has schema 5's heads and shapes: it loads, playing plain swings.
    assert registry.schema_problem({**checkpoint, 'action_schema_version': _native.OLDEST_ACTION_SCHEMA}) is None
    assert checkpoint['action_schema_version'] == action                # a saved checkpoint records this code's


class _Task:  # pylint: disable=too-few-public-methods
    """A SpecialistConfig's two fields ``registry.split_problem`` reads."""

    def __init__(self, split_swing: bool):
        self.name = 'darknut'
        self._items = {'split_swing': True} if split_swing else {}

    def to_dict(self):
        return {'items': self._items}


def test_a_family_with_the_split_swing_on_refuses_a_network_that_never_trained_with_it(tmp_path):
    """Lead, Dec 13: a network that never learned the split (action schema 4, or saved by a run that never offered
    it) is refused by a family with ``items: {split_swing: true}`` at load, naming the switch; the stamp decides, so a
    schema 4 network saved again by this code (stamped schema 5) is refused all the same."""
    old = {'action_schema_version': _native.OLDEST_ACTION_SCHEMA}
    assert registry.split_problem(old, _Task(False)) is None
    registry.check_split(old, 'x.pt', [_Task(False)])
    with pytest.raises(registry.SchemaMismatchError, match=r"x.pt: can't play this model: action schema 4 has no "
                                                           r"split swing, and darknut turns it on \(items: "
                                                           r"\{split_swing: true\}\)"):
        registry.check_split(old, 'x.pt', [_Task(False), _Task(True)])
    network = _trained()[0]
    resaved = registry.load_checkpoint(registry.save_checkpoint('d1-test', 'off', network, root=tmp_path))
    assert resaved['action_schema_version'] == _native.ACTION_SCHEMA_VERSION and resaved['split_swing'] is False
    assert "never trained with the split swing offered" in registry.split_problem(resaved, _Task(True))
    assert registry.split_trained([_Task(False), _Task(True)]) and not registry.split_trained([_Task(False)])
    trained = registry.save_checkpoint('d1-test', 'on', network, root=tmp_path, split_swing=True)
    assert registry.split_problem(registry.load_checkpoint(trained), _Task(True)) is None

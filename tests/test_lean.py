"""The lean PPO update (``triforce.lean``, docs/performance.md "The lean update"): level 1 gives the update's own bits,
level 2 its mathematics."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from triforce import lean, nets, registry
from triforce.lab import rehearse, train
from triforce.lab.auxiliary import AuxLoss
from triforce.lab.collect import BufferSet, MultiCollector, Teachers
from triforce.lab.recipe import network_reads
from triforce.lab.rehearse import Rehearsal
from triforce.metrics import MetricsLogger
from triforce.nets.hitnet import HitNet
from triforce.ppo import PPO, Collector, PPOConfig
from triforce.rollout_buffer import RolloutBuffer, compute_returns_together

from .conftest import lab_start_task as start_task
from .networks import native_spec, random_network
from .test_hitnet import _obs

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
SMALL = {'d_model': 32, 'layers': 2, 'link_out': 32, 'hidden_dim': 32, 'depth': 2, 'hit_dim': 32, 'hit_depth': 1,
         'feed': True, 'tokens': ['type', 'features', 'rel', 'threat']}
FAMILIES = {'a': 2, 'b': 1, 'c': 3}         # envs a family
STEPS = 11


def _network(seed=0):
    torch.manual_seed(seed)
    network = nets.create('hitnet', native_spec(), **SMALL)
    with torch.no_grad():                   # the hit head starts at 0: give it something to say
        network.hit_head.weight.normal_(0, 0.1)
    return network


def _rows(count: int, seed: int) -> dict:
    """``count`` random observations over seven different grids."""
    obs = _obs(count, seed)
    obs['grid'] = obs['grid'][:7][torch.arange(count) % 7]
    return obs


def _filled(buffer: RolloutBuffer, network, seed: int):
    """Random rows as a pool would have written them, the actions legal ones of ``network``."""
    gen = torch.Generator().manual_seed(seed)
    count = buffer.n_envs * (buffer.memory_length + 1)
    obs = _rows(count, seed)
    for key, value in buffer.observation.items():
        value.copy_(obs[key].view(value.shape))
    buffer.masks.copy_(torch.rand(buffer.masks.shape, generator=gen) < 0.7)
    buffer.masks[..., 0] = True
    with torch.no_grad():
        actions = network.evaluate(obs, buffer.masks.view(count, -1), deterministic=True).actions
    buffer.actions.copy_(actions.view(buffer.n_envs, -1, 3)[:, :-1])
    shape = buffer.rewards.shape
    buffer.rewards.copy_(torch.randn(shape, generator=gen))
    buffer.bootstrap_value.copy_(torch.randn(shape, generator=gen) * (torch.rand(shape, generator=gen) < 0.1))
    buffer.frames.copy_(torch.randint(1, 33, shape, generator=gen).float())
    buffer.dones.copy_((torch.rand(buffer.dones.shape, generator=gen) < 0.1).float())
    buffer.health_lost.copy_((torch.rand(shape, generator=gen) < 0.3).float())
    buffer.tried_actions.copy_(torch.stack([torch.randint(0, n, buffer.tried_lost.shape, generator=gen)
                                            for n in (11, 8, 4)], dim=-1))
    buffer.tried_lost.copy_(torch.randint(-1, 2, buffer.tried_lost.shape, generator=gen))


def _collector(network, level: int, teachers=None, steps=None, pinned: bool = False) -> MultiCollector:
    """A collector whose rollouts are taken: random rows, the same for every ``level`` (``steps``: each family's)."""
    spec = {k: {'shape': v['shape'], 'dtype': 'int64' if v['vocab'] else 'float32'} for k, v in native_spec().items()}
    out = object.__new__(MultiCollector)
    out.keys, out.collectors, out.teachers, out.lean = list(FAMILIES), [], teachers, level
    out.serve_stats = {}
    out.reads = frozenset(network_reads(network))
    out.keep_aux = ('hit',)
    if teachers is not None:
        out.reads |= frozenset().union(*map(network_reads, teachers.networks.values()))
    for i, (envs, length) in enumerate(zip(FAMILIES.values(), steps or [STEPS] * 3)):
        collector = Collector(SimpleNamespace(num_envs=envs, obs_spec=spec), length, 0.99, 0.95, pinned=pinned,
                              tried={'candidates': 2})
        _filled(collector.buffer, network, 100 + i)
        out.collectors.append(collector)
    return out


def _teachers(weights: dict, device: str = 'cpu') -> Teachers:
    """A teacher a family, the last of another kind (it reads the grids themselves)."""
    out = object.__new__(Teachers)
    out.device = torch.device(device)
    out.weights = {key: weights.get(key, 1.0) for key in FAMILIES}
    out.networks = {key: _network(20 + i).to(device).eval() for i, key in enumerate(FAMILIES)}
    out.networks['c'] = random_network(30).to(device).eval()
    out.wandless = set()
    return out


def _cache(path, rows: int = 60):
    obs = _rows(rows, 9)
    path.mkdir()
    for key, value in obs.items():
        np.save(path / f'obs_{key}.npy', value.numpy().astype(lean.NARROW.get(key, np.float32)))
    np.save(path / 'action_mask.npy', np.ones((rows, 143), dtype=bool))
    np.save(path / 'teacher_joint.npy', torch.log_softmax(torch.randn(rows, 352), -1).numpy().astype(np.float16))
    np.save(path / 'teacher_value.npy', torch.randn(rows).numpy())
    np.save(path / 'key.npy', np.zeros(rows, dtype=np.uint8))
    (path / 'cache.json').write_text(json.dumps({'keys': ['x'], 'fields': [
        *(f'obs/{k}' for k in obs), 'action_mask', 'teacher_joint', 'teacher_value']}))
    return path


def _update(cache, level: int, weights=None, demos=False, device='cpu', ppo=None, **config):
    """(weights, Adam state, stats) after a readied rollout and its update at ``level`` (``ppo``: its settings)."""
    network = _network().to(device)
    network.link_only = level >= 2
    collector = _collector(_network(), level, None if weights is None else _teachers(weights, device),
                           steps=config.pop('steps', None), pinned=device == 'cuda' and level > 0)
    torch.manual_seed(5)
    collector.ready(network, device)
    learner = PPO(PPOConfig(**{'num_epochs': 3, 'target_kl': None, 'kl_rollback': None,
                               'demo_bc_coeff': 0.1 if demos else 0.0, **config}), device=device)
    learner.lean, learner.teacher_coeff, learner.rehearsal_coeff = level, 1.0, 3.0
    learner.aux_losses = [AuxLoss.parse('hit=hit:0.5')]
    learner.rehearsal = Rehearsal(cache, ['x'], 40, seed=1, reads=network_reads(network) if level else None,
                                  values='rehearsal_value_coeff' in (ppo or {}))
    if level >= 2:
        learner.rehearsal.number_grids(device)
    if demos:
        rows = 50
        learner.demo_batch = (_rows(rows, 8), torch.ones(rows, 143, dtype=torch.bool), torch.zeros(rows, 3).long())
    for name, value in (ppo or {}).items():
        setattr(learner, name, value)
    torch.manual_seed(6)
    stats = learner.optimize(network, collector.buffer)
    return network.state_dict(), learner.optimizer.state_dict()['state'], stats


def test_the_rehearsed_values_are_pulled_to_the_teachers(tmp_path):
    """``rehearsal_value_coeff``: over the update the value of the rehearsed rows comes nearer to the teachers' than
    without it; at 0 the statistic is absent."""
    cache = _cache(tmp_path / 'cache')
    teacher = torch.from_numpy(np.load(cache / 'teacher_value.npy'))
    obs, gaps = _rows(60, 9), []
    for coeff in (0.0, 5.0):
        ppo = {'rehearsal_value_coeff': coeff} if coeff else {}
        weights, _, stats = _update(cache, 0, ppo=ppo, learning_rate=1e-3)
        assert ('losses/rehearse_value_gap' in stats) == bool(coeff)
        network = _network()
        network.load_state_dict(weights)
        with torch.no_grad():
            gaps.append(float((network.eval().get_value(obs).view(-1) - teacher).abs().mean()))
    assert gaps[1] < gaps[0]


CASES = {'no teachers': {}, 'every teacher weight 0': {'weights': dict.fromkeys(FAMILIES, 0.0)},
         'one weight 0, one 0.5': {'weights': {'a': 0.0, 'b': 0.5}}, 'demonstrations': {'demos': True},
         'teachers faded out': {'weights': {'a': 0.0}, 'ppo': {'teacher_coeff': 0.0}},
         'teacher values': {'weights': {'a': 0.0}, 'ppo': {'teacher_value_coeff': 0.5}},
         'rehearsed values held': {'ppo': {'rehearsal_value_coeff': 0.06}},
         'rollouts of unlike lengths': {'steps': [11, 7, 9]},
         'stopped by the KL': {'learning_rate': 3e-3, 'target_kl': 1e-3, 'kl_rollback': None},
         'rolled back by the KL': {'learning_rate': 3e-2, 'target_kl': 1e-3, 'kl_rollback': 1.0}}


@pytest.mark.parametrize('case', CASES)
def test_level_1_gives_the_updates_own_bits(tmp_path, case):
    """Weights, Adam's state and every statistic, whatever terms the update has."""
    cache = _cache(tmp_path / 'cache')
    (old, old_adam, old_stats), (new, new_adam, new_stats) = (_update(cache, level, **CASES[case]) for level in (0, 1))
    stopped = 'KL' in case
    assert (old_stats['losses/updates'] < 12) == stopped == bool(old_stats['losses/kl_early_stop'])
    assert old_stats['losses/kl_rollback'] == ('rolled back' in case)
    for name, value in old.items():
        assert torch.equal(value, new[name]), name
    for index, state in old_adam.items():
        assert all(torch.equal(value, new_adam[index][name]) for name, value in state.items()), index
    assert old_stats == new_stats


@pytest.mark.parametrize('case', [case for case in CASES if 'KL' not in case])
def test_level_2_gives_the_same_update_within_rounding(tmp_path, case, monkeypatch):
    calls = []
    evaluate = HitNet.evaluate
    monkeypatch.setattr(HitNet, 'evaluate', lambda *a, **k: calls.append(1) or evaluate(*a, **k))
    cache = _cache(tmp_path / 'cache')
    old, _, old_stats = _update(cache, 0, **CASES[case])
    before = len(calls)
    new, _, new_stats = _update(cache, 2, **CASES[case])
    assert len(calls) == 2 * before - 1         # the hit head's held-out reading took no forward of its own
    assert old.keys() == new.keys() and old_stats.keys() == new_stats.keys()
    for name, value in old.items():
        assert torch.allclose(value, new[name], atol=2e-5), name
    for name, value in old_stats.items():
        assert new_stats[name] == pytest.approx(value, rel=1e-3, abs=1e-5), name


@CUDA
@pytest.mark.parametrize('level', [1, 2])
def test_a_lean_update_on_the_gpu_is_the_update_as_it_was(tmp_path, monkeypatch, level):
    """From page-locked rollouts, with the asynchronous copies (the bits themselves, under deterministic kernels, are
    ``scripts/experiments/fast_update/replay.py --what exact``'s, on real updates)."""
    cache, case = _cache(tmp_path / 'cache'), CASES['one weight 0, one 0.5']
    monkeypatch.setattr(rehearse.gpu, 'room', lambda device: 2 * rehearse.PLACE_MARGIN)
    (old, _, old_stats), (new, _, new_stats) = (_update(cache, at, device='cuda', **case) for at in (0, level))
    assert new_stats.pop('charts/rehearse_on_card') == 1.0 and old_stats.keys() == new_stats.keys()
    for name, value in old.items():
        assert torch.allclose(value, new[name], atol=2e-5), name
    for name, value in old_stats.items():
        assert new_stats[name] == pytest.approx(value, rel=1e-3, abs=1e-5), name


@pytest.mark.parametrize('layers', [1, 2])
@pytest.mark.parametrize('hit', ['joint', 'kind_direction'])
def test_links_lone_token_plays_the_same_in_64_bits(monkeypatch, layers, hit):
    """As the served copy and the recompute run it, without gradients: also in rooms with no monster at all."""
    monkeypatch.setattr(torch.Tensor, 'float', torch.Tensor.double)
    network = nets.create('hitnet', native_spec(), **{**SMALL, 'layers': layers, 'hit': hit}).double().eval()
    obs = {k: v.double() if v.is_floating_point() else v for k, v in _rows(12, 4).items()}
    obs['entity_features'][:4, :, 0] = 0
    obs['entity_features'][4:8, 3:, 0] = 0
    with torch.no_grad():
        full = network.heads(obs)[0]
        network.link_only = True
        lone = network.heads(obs)[0]
    for a, b in ((full.flat(), lone.flat()), (full.value, lone.value), (full.aux['hit'], lone.aux['hit'])):
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-12)


def test_level_2s_gradient_is_the_same_in_64_bits(monkeypatch):
    """The table of grids and Link's lone token change the order of the sums and nothing else: in float64 the gradients
    agree to rounding there."""
    monkeypatch.setattr(torch.Tensor, 'float', torch.Tensor.double)
    network, rows = _network().double(), 21
    obs = {k: v.double() if v.is_floating_point() else v for k, v in _rows(rows, 3).items()}
    obs['entity_features'][:, 5:, 0] = 0        # empty slots: masked in both
    table, number = lean.once_each(obs['grid'])
    assert len(table) == 7
    numbered = {**{k: v for k, v in obs.items() if k != 'grid'}, lean.GRID_ROW: number, lean.GRID_TABLE: table}

    def gradients(own, link_only):
        network.link_only = link_only
        network.zero_grad()
        out = network.evaluate(own, torch.ones(rows, 143, dtype=torch.bool), torch.zeros(rows, 3).long())
        (out.log_prob.sum() + out.value.pow(2).sum() + out.aux['hit'].pow(2).sum()).backward()
        return {name: p.grad.clone() for name, p in network.named_parameters()}

    old, new = gradients(obs, False), gradients(numbered, True)
    for name, grad in old.items():
        assert (grad - new[name]).abs().max() <= 1e-12 * max(1.0, float(grad.abs().max())), name


def test_once_each_compares_the_grids_themselves(monkeypatch):
    """A hash two grids share must not merge them."""
    grids = _obs(40, 1)['grid'][torch.arange(40) % 9].to(torch.uint8)
    table, number = lean.once_each(grids)
    assert len(table) == 9 and torch.equal(table[number], grids)
    randint = torch.randint
    monkeypatch.setattr(torch, 'randint', lambda *a, **k: randint(*a, **k) * 0)
    table, number = lean.once_each(grids)
    assert len(table) == 9 and torch.equal(table[number], grids)


def test_the_returns_of_every_buffer_in_one_loop_are_each_buffers_own():
    network = _network()
    buffers = [c.buffer for c in _collector(network, 0).collectors]
    last = [torch.randn(b.n_envs) for b in buffers]
    apart = copy.deepcopy(buffers)
    for buffer, value in zip(apart, last):
        buffer.compute_returns(value)
    compute_returns_together(buffers, last)
    for one, other in zip(buffers, apart):
        assert torch.equal(one.returns, other.returns) and torch.equal(one.advantages, other.advantages)
        assert torch.equal(one.last_values, other.last_values) and one.returns.abs().sum() > 0


def test_a_teacher_of_weight_0_does_not_run(monkeypatch):
    teachers, network = _teachers({'a': 0.0, 'c': 0.0}), _network()
    ran = []
    label = Teachers.label
    monkeypatch.setattr(Teachers, 'label', lambda self, key, *rest: ran.append(key) or label(self, key, *rest))
    collector = _collector(network, 1, teachers)
    collector.ready(network, 'cpu')
    assert ran == ['b']
    batch = collector.buffer.flatten('cpu')
    rows = batch['family'] == 1
    assert torch.isfinite(batch['teacher_joint'][rows]).any(-1).all()
    assert not torch.isfinite(batch['teacher_joint'][~rows]).any()
    assert isinstance(collector.buffer, BufferSet) and all(b.card is None for b in collector.buffer.buffers)


@CUDA
def test_the_rehearsals_rows_on_the_card_draw_as_from_host_memory(tmp_path, monkeypatch, capsys):
    """The same draws before and after ``place``; with no room for the rows they stay, said once and recorded: too
    little in the job's own memory, a move that fails half way, or a run told to leave them."""
    cache, room = _cache(tmp_path / 'cache'), [2 * rehearse.PLACE_MARGIN]
    monkeypatch.setattr(rehearse.gpu, 'room', lambda device: room[0])
    reads = network_reads(_network())
    host, card, numbered, full = (Rehearsal(cache, ['x'], 40, seed=1, reads=reads, values=True) for _ in range(4))
    numbered.number_grids('cuda')
    assert card.place('cuda')['card'] and numbered.place('cuda')['card']
    room[0] = rehearse.PLACE_MARGIN
    short = []
    monkeypatch.setattr(rehearse, 'card_short', lambda megabytes, what: short.append(megabytes))
    assert not full.place('cuda')['card'] and full.place('cuda') is full.placed
    assert capsys.readouterr().out.count('stay in host memory') == 1
    assert len(short) == 1 and short[0] > rehearse.PLACE_MARGIN / rehearse.gpu.MB       # asked for next time
    room[0] = 2 * rehearse.PLACE_MARGIN
    assert full.place('cuda') is full.placed and not full.placed['card']        # settled at the first update
    failed, told = (Rehearsal(cache, ['x'], 40, seed=1, reads=reads, values=True) for _ in range(2))
    move, moves = torch.Tensor.to, []

    def out_of_memory(self, *args, **kwargs):
        moves.append(1)
        if len(moves) == 4:
            raise torch.OutOfMemoryError('the test')
        return move(self, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, 'to', out_of_memory)
        assert 'the card had no room' in failed.place('cuda')['why']
    assert failed.place('cuda') is failed.placed and len(moves) == 4        # not tried again
    assert not any(v.is_cuda for v in (*failed.obs.values(), failed.masks, failed.joint))
    with monkeypatch.context() as patch:
        patch.setenv(rehearse.CARD_ENV, '0')
        assert rehearse.CARD_ENV in told.place('cuda')['why']
    assert not told.place('cuda')['card']
    assert 'entity_contact' not in card.obs and card.masks.is_cuda and not full.masks.is_cuda
    for _ in range(3):
        want = host.sample(16, 'cuda')
        for other in (card, full, numbered, failed, told):
            obs, masks, joint, value = other.sample(16, 'cuda')
            obs = lean.with_grids(obs)
            assert obs.keys() == want[0].keys() and torch.equal(masks, want[1]) and torch.equal(joint, want[2])
            assert torch.equal(value, want[3])
            assert all(obs[k].dtype == v.dtype and torch.equal(obs[k], v) for k, v in want[0].items())


def test_the_level_is_the_networks_and_a_resumed_runs_own(monkeypatch, capsys):
    assert lean.requested() == 2
    wide = nets.create('wide', native_spec(), hidden_dim=16, depth=1)
    assert train.lean_level(_network(), 'ppo', 2) == 2 and capsys.readouterr().out == ''
    assert train.lean_level(wide, 'ppo', 2) == 0 and 'WidePolicy' in capsys.readouterr().out
    assert train.lean_level(_network(), 'imitate', 2) == 0 and 'imitate' in capsys.readouterr().out
    args, allowed = SimpleNamespace(except_=[]), SimpleNamespace(except_=['training.switches'])
    new = {'lean': 2, 'deterministic': True}
    assert train.update_choice(args, None) == new
    old, first = (SimpleNamespace(record={'manifest': {'training': {'switches': switches}}})
                  for switches in ({'sync': False}, {'lean': 1}))
    assert train.update_choice(args, old) == {'lean': 0, 'deterministic': False}
    assert train.update_choice(args, first) == {'lean': 1, 'deterministic': False}
    assert train.update_choice(allowed, old) == new and capsys.readouterr().out == ''
    monkeypatch.setenv(lean.LEAN_ENV, '2')
    assert train.update_choice(args, old)['lean'] == 0
    assert "the resumed run's own switches" in capsys.readouterr().out
    assert 'lean' not in train.update_switches() and 'deterministic' not in train.update_switches()
    switches = train.update_switches(2, True)
    assert (switches['lean'], switches['deterministic']) == (2, True)
    assert 'lean level 2' in train.switches_text(switches) and 'deterministic' in train.switches_text(switches)
    monkeypatch.setenv(lean.LEAN_ENV, '3')
    with pytest.raises(SystemExit, match='0, 1 or 2'):
        lean.requested()


def _argv(tmp_path, *more):
    return ['--name', 'lean', '--run-id', 'r1', '--families', f'ow-start={start_task()}', '--all-routes', '--parallel',
            '2', '--steps-per-update', '64', '--device', 'cpu', '--models-dir', str(tmp_path), '--seed', '5',
            '--arch', 'hitnet', '--arch-config', json.dumps({**SMALL, 'tokens': ['type', 'features', 'rel']}),
            '--aux', 'hit=hit:0.5', '--try-others', '2:0.5', *more]


@pytest.mark.parametrize('level', ['1', None])
def test_a_lean_run_trains_records_its_level_and_resumes_at_it(tmp_path, monkeypatch, level):
    if level:
        monkeypatch.setenv(lean.LEAN_ENV, level)
    level = level or '2'
    argv = _argv(tmp_path, '--save-every', '1')
    interrupted = PPO.optimize
    seen = []

    def stop_at_the_second(self, network, buffer):
        seen.append((self.lean, network.link_only))
        if len(seen) == 2:
            raise KeyboardInterrupt
        return interrupted(self, network, buffer)
    monkeypatch.setattr(PPO, 'optimize', stop_at_the_second)
    run = train.main([*argv, '--iterations', '2'])
    monkeypatch.setenv(lean.LEAN_ENV, '0')
    assert train.main([*argv, '--iterations', '2', '--resume', 'lean/r1']) == run
    assert seen == [(int(level), level == '2')] * 3
    record = json.loads((run / 'run.json').read_text())
    switches = record['manifest']['training']['switches']
    assert switches['lean'] == int(level) and switches['deterministic']
    assert len((run / 'metrics.jsonl').read_text().splitlines()) == 2


def test_a_full_disk_at_the_last_scalars_costs_no_checkpoint(tmp_path, monkeypatch):
    """The scalars' thread hands its error over as the logger closes: after the last iteration is saved."""
    def full(*_, **__):
        raise OSError('disk full')
    monkeypatch.setattr(SummaryWriter, 'add_scalar', full)
    with pytest.raises(OSError, match='disk full'):
        train.main(_argv(tmp_path, '--iterations', '1', '--save-every', '10'))
    assert registry.load_checkpoint(tmp_path / 'lean' / 'r1')['iterations'] == 1


def test_the_scalars_thread_writes_everything_and_hands_on_its_error(tmp_path, monkeypatch):
    written = []
    monkeypatch.setattr(SummaryWriter, 'add_scalar', lambda _, name, value, step: written.append((name, value, step)))
    logger = MetricsLogger(str(tmp_path))
    logger.log(1, 32, {'a': 1.0, 'b': float('nan')})
    logger.log(2, 64, {'a': 2.0})
    logger.close()
    assert written == [('a', 1.0, 32), ('a', 2.0, 64)]

    def full(*_, **__):
        raise OSError('disk full')
    monkeypatch.setattr(SummaryWriter, 'add_scalar', full)
    logger = MetricsLogger(str(tmp_path / 'full'))
    logger.log(1, 32, {'a': 1.0})
    with pytest.raises(OSError, match='disk full'):
        logger.close()

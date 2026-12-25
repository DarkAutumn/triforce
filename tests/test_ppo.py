"""PPO trainer: learning a synthetic dict-obs bandit, KL rollback/early stop, pool rollouts, the behavior-cloning
(``demo_batch``) term."""

import copy
import itertools
import random

import numpy as np
import pytest
import torch

from triforce.actions import Action
from triforce.model import MASK_KEY
from triforce.model import ModelConfig, ZeldaPolicy
from triforce.ppo import PPO, Collector, PPGStore, PPOConfig, compute_demo_accuracy

from . import synthetic

SMALL = ModelConfig(hidden_dim=64, entity_d_model=32, entity_ff_dim=64, entity_out_dim=32, grid_channels=(8, 8, 8),
                    grid_out_dim=32)


def _bandit_pool(n_envs=1):
    seeds = itertools.count()
    return synthetic.ListPool(lambda: synthetic.BanditEnv(seed=next(seeds)), n_envs)


def _seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _greedy_bandit_actions(network):
    rng = np.random.default_rng(123)
    result = {}
    with torch.no_grad():
        for room in synthetic.BANDIT_TARGETS:
            obs = synthetic.random_observation(rng, room=room, present=2)
            result[room] = Action.from_indices(*network.get_action(obs, deterministic=True)[0].tolist())
    return result


def test_ppo_learns_dict_obs_bandit():
    _seed()
    network = ZeldaPolicy(synthetic.observation_space(), SMALL)
    ppo = PPO(PPOConfig(target_steps=256, learning_rate=2e-3, num_epochs=4, ent_coeff=0.0, target_kl=0.05))
    history = []
    # Rollouts run one update behind (overlapped with the update), so the last rollout shows the policy after
    # iterations - 2 updates.
    ppo.train(network, _bandit_pool(), iterations=14,
              callback=lambda result: history.append(result.rollout.summary()['reward/total']))
    assert _greedy_bandit_actions(network) == synthetic.BANDIT_TARGETS
    assert history[-1] > 0.9 and np.mean(history[:2]) < 0.5


def _filled_buffer(network, n_envs=1, steps=128):
    collector = Collector(_bandit_pool(n_envs), steps, 0.99, 0.95)
    collector.collect(network, 'cpu')
    return collector.buffer


def test_kl_rollback_restores_weights_and_optimizer_state():
    _seed()
    network = ZeldaPolicy(synthetic.observation_space(), SMALL)
    buffer = _filled_buffer(network)
    ppo = PPO(PPOConfig(num_epochs=1, target_kl=None, kl_rollback=None))
    ppo.optimize(network, buffer)              # builds real Adam moments to restore later

    weights = copy.deepcopy(network.state_dict())
    optimizer_state = copy.deepcopy(ppo.optimizer.state_dict())
    ppo.config = PPOConfig(learning_rate=1.0, num_epochs=3, target_kl=1e-6, kl_rollback=1.0)
    for group in ppo.optimizer.param_groups:
        group['lr'] = 1.0
    stats = ppo.optimize(network, buffer)

    assert stats['losses/kl_rollback'] == 1.0
    for key, value in network.state_dict().items():
        assert torch.equal(value, weights[key]), key
    restored = ppo.optimizer.state_dict()
    for param_id, state in optimizer_state['state'].items():
        for key, value in state.items():
            assert torch.equal(restored['state'][param_id][key], value), (param_id, key)


def test_a_rolled_back_update_lowers_the_learning_rate_only_when_asked():
    """``rollback_lr_factor`` (off by default): each rolled-back update multiplies the next update's rate by it, the
    stats show the rate and scale the update used, and ``rollback_lr_clean`` updates in a row that pass bring the
    configured rate back; a checkpoint's ``lr_state`` restores it."""
    _seed()
    network = ZeldaPolicy(synthetic.observation_space(), SMALL)
    buffer = _filled_buffer(network)
    rate = 0.01
    rolls = {'learning_rate': rate, 'num_epochs': 3, 'target_kl': 1e-6, 'kl_rollback': 1.0}  # every update rolls back
    passes = {'learning_rate': rate, 'num_epochs': 1, 'target_kl': None, 'kl_rollback': None}
    ppo = PPO(PPOConfig(**rolls))
    stats = ppo.optimize(network, buffer)
    assert stats['losses/kl_rollback'] == 1.0 and ppo.optimizer.param_groups[0]['lr'] == rate    # as before
    assert 'charts/lr_scale' not in stats and ppo.lr_state() == {'scale': 1.0, 'clean': 0}

    ppo = PPO(PPOConfig(**rolls, rollback_lr_factor=0.5, rollback_lr_clean=2))
    weights = copy.deepcopy(network.state_dict())
    for scale in (1.0, 0.5):                        # still past the limit at half the rate: halved again
        stats = ppo.optimize(network, buffer)
        assert (stats['losses/kl_rollback'], stats['charts/learning_rate'], stats['charts/lr_scale']) == (
            1.0, rate * scale, scale)
        assert ppo.optimizer.param_groups[0]['lr'] == rate * scale / 2
    assert ppo.lr_state() == {'scale': 0.25, 'clean': 0}
    for key, value in network.state_dict().items():
        assert torch.equal(value, weights[key]), key
    # two updates in a row that pass: the first still at the lowered rate, then the configured one is back
    ppo.config = PPOConfig(**passes, rollback_lr_factor=0.5, rollback_lr_clean=2)
    assert ppo.optimize(network, buffer)['charts/learning_rate'] == rate / 4
    assert ppo.lr_state() == {'scale': 0.25, 'clean': 1}
    resumed = PPO(ppo.config, optimizer_state=copy.deepcopy(ppo.optimizer.state_dict()))
    resumed.restore_lr(ppo.lr_state())
    assert resumed.setup_optimizer(network).param_groups[0]['lr'] == rate / 4 and resumed.clean_updates == 1
    assert ppo.optimize(network, buffer)['charts/learning_rate'] == rate / 4
    assert ppo.lr_state() == {'scale': 1.0, 'clean': 0} and ppo.optimizer.param_groups[0]['lr'] == rate
    # rollback_lr_clean 0: lowered for the rest of the run
    ppo = PPO(PPOConfig(**rolls, rollback_lr_factor=0.5))
    ppo.optimize(network, buffer)
    ppo.config = PPOConfig(**passes, rollback_lr_factor=0.5)
    for _ in range(3):
        assert ppo.optimize(network, buffer)['charts/learning_rate'] == rate / 2


def test_halving_the_rate_gets_an_update_through_that_rolls_back_for_good_at_the_full_rate():
    """The freeze and its cure (gen7-darknut-5x05/c1): an update whose one gradient step moves the policy past the
    rollback limit is undone, weights and optimizer, so the same step comes again and rolls back again, for good; at
    half the rate the same step stays inside the limit and the network trains on."""
    def update(ppo, network, buffer):
        _seed(1)                                    # the same minibatches every time: the very same step again
        return ppo.optimize(network, buffer)

    def fresh():
        _seed()
        network = ZeldaPolicy(synthetic.observation_space(), SMALL)
        return network, _filled_buffer(network)

    # The KL one step leaves (read at the second minibatch) at the full rate and at half of it; the limit between.
    step = {'num_epochs': 1, 'minibatches': 2, 'ent_coeff': 0.0}
    moved = []
    for rate in (1e-3, 5e-4):
        network, buffer = fresh()
        moved.append(update(PPO(PPOConfig(learning_rate=rate, target_kl=None, kl_rollback=None, **step)), network,
                            buffer)['losses/approx_kl'])
    assert moved[0] > 2 * moved[1] > 0
    limit = (moved[0] * moved[1]) ** 0.5

    network, buffer = fresh()
    weights = copy.deepcopy(network.state_dict())
    frozen = PPO(PPOConfig(learning_rate=1e-3, target_kl=limit, kl_rollback=1.0, **step))
    assert [update(frozen, network, buffer)['losses/kl_rollback'] for _ in range(4)] == [1.0] * 4
    assert all(torch.equal(value, weights[key]) for key, value in network.state_dict().items())

    halved = PPO(PPOConfig(learning_rate=1e-3, target_kl=limit, kl_rollback=1.0, rollback_lr_factor=0.5, **step))
    stats = [update(halved, network, buffer) for _ in range(2)]
    assert [s['losses/kl_rollback'] for s in stats] == [1.0, 0.0]
    assert [s['charts/learning_rate'] for s in stats] == [1e-3, 5e-4]
    assert stats[1]['losses/approx_kl'] == pytest.approx(moved[1])
    assert not all(torch.equal(value, weights[key]) for key, value in network.state_dict().items())


def _assert_same(network, weights, optimizer, optimizer_state):
    for key, value in network.state_dict().items():
        assert torch.equal(value, weights[key]), key
    restored = optimizer.state_dict()
    assert restored['state'].keys() == optimizer_state['state'].keys()
    for param_id, state in optimizer_state['state'].items():
        for key, value in state.items():
            assert torch.equal(torch.as_tensor(restored['state'][param_id][key]), torch.as_tensor(value)), key


def _interrupt_on_step(optimizer, call):
    """Makes ``optimizer.step`` raise KeyboardInterrupt on its ``call``-th call (after stepping the earlier ones)."""
    step, calls = optimizer.step, []

    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == call:
            raise KeyboardInterrupt("test")
        return step(*args, **kwargs)

    optimizer.step = interrupted
    return calls


@pytest.mark.parametrize('rollback', [True, False])
def test_an_interrupted_update_leaves_weights_and_optimizer_as_before(rollback):
    """An exception mid-epoch restores the weights and the optimizer state from before the update (F084)."""
    _seed()
    network = ZeldaPolicy(synthetic.observation_space(), SMALL)
    buffer = _filled_buffer(network)
    config = PPOConfig(num_epochs=2) if rollback else PPOConfig(num_epochs=2, target_kl=None, kl_rollback=None)
    ppo = PPO(config)
    ppo.optimize(network, buffer)              # real Adam moments
    weights = copy.deepcopy(network.state_dict())
    optimizer_state = copy.deepcopy(ppo.optimizer.state_dict())
    calls = _interrupt_on_step(ppo.optimizer, 3)
    with pytest.raises(KeyboardInterrupt):
        ppo.optimize(network, buffer)
    assert len(calls) == 3
    _assert_same(network, weights, ppo.optimizer, optimizer_state)


def test_an_interrupted_auxiliary_phase_leaves_weights_and_its_optimizer_as_before():
    _seed()
    network = ZeldaPolicy(synthetic.observation_space(), SMALL)
    ppo = PPO(PPOConfig(num_epochs=1, ppg=True, ppg_aux_epochs=2))
    ppo.ppg = PPGStore()
    ppo.ppg.add(_filled_buffer(network))
    ppo.auxiliary_phase(network)               # builds the aux optimizer's moments
    ppo.ppg.add(_filled_buffer(network))
    weights = copy.deepcopy(network.state_dict())
    optimizer_state = copy.deepcopy(ppo.aux_optimizer.state_dict())
    _interrupt_on_step(ppo.aux_optimizer, 3)
    with pytest.raises(KeyboardInterrupt):
        ppo.auxiliary_phase(network)
    _assert_same(network, weights, ppo.aux_optimizer, optimizer_state)


def test_kl_early_stop_without_rollback_keeps_update():
    _seed()
    network = ZeldaPolicy(synthetic.observation_space(), SMALL)
    buffer = _filled_buffer(network)
    weights = copy.deepcopy(network.state_dict())
    ppo = PPO(PPOConfig(learning_rate=0.05, num_epochs=10, target_kl=1e-6, kl_rollback=None))
    stats = ppo.optimize(network, buffer)
    assert stats['losses/kl_early_stop'] == 1.0 and stats['losses/kl_rollback'] == 0.0
    assert stats['losses/updates'] < 10 * 4
    assert any(not torch.equal(v, weights[k]) for k, v in network.state_dict().items())


def test_pool_envs_fill_buffer_and_metrics():
    _seed()
    network = ZeldaPolicy(synthetic.observation_space(), SMALL)
    ppo = PPO(PPOConfig(target_steps=64, num_epochs=1))
    pool, polled = _bandit_pool(2), []
    poll = pool.poll_events
    pool.poll_events = lambda: polled.append(poll()) or polled[-1]
    results = []
    ppo.train(network, pool, iterations=2, callback=results.append)
    assert [r.iteration for r in results] == [1, 2]
    assert results[-1].total_steps == 128
    summary = results[0].rollout.summary()
    assert summary['rollout/steps'] == 64 and summary['episodes'] == 64     # one-step episodes, 2 × 32
    outcomes = [event['info']['outcome'] for event in polled[0]]             # the first rollout's episodes
    assert len(outcomes) == 64 and summary['success_rate'] == outcomes.count('success') / 64


class _BatchSizes(ZeldaPolicy):
    """Records the batch size of every train-mode ``evaluate``."""
    sizes: list

    def evaluate(self, obs, masks, actions):
        if self.training:
            self.sizes.append(int(actions.shape[0]))
        return super().evaluate(obs, masks, actions)


def test_minibatches_split_the_batch_into_equal_parts():
    """63 rows in 4 minibatches: 16/16/16/15 each epoch, never a tiny tail that decides the KL stop (F167)."""
    _seed()
    network = _BatchSizes(synthetic.observation_space(), SMALL)
    network.sizes = []
    buffer = _filled_buffer(network, n_envs=3, steps=21)
    network.sizes.clear()
    stats = PPO(PPOConfig(num_epochs=2, minibatches=4, target_kl=None, kl_rollback=None)).optimize(network, buffer)
    assert len(network.sizes) == 8 and min(network.sizes) >= 15 and sum(network.sizes) == 2 * 63
    assert stats['losses/updates'] == 8


def _demo_batch():
    rng = np.random.default_rng(5)
    observations, targets = [], []
    for room, action in synthetic.BANDIT_TARGETS.items():
        for _ in range(4):
            observations.append(synthetic.random_observation(rng, room=room, present=2))
            targets.append(action.to_indices())
    masks = torch.as_tensor(np.stack([o['action_mask'] for o in observations]))
    stacked = {k: torch.as_tensor(np.stack([o[k] for o in observations])) for k in observations[0] if k != MASK_KEY}
    return stacked, masks, torch.as_tensor(np.stack(targets))


def test_demo_regularization_pulls_policy_toward_demo():
    _seed()
    network = ZeldaPolicy(synthetic.observation_space(), SMALL)
    batch = _demo_batch()
    buffer = _filled_buffer(network)
    ppo = PPO(PPOConfig(learning_rate=1e-3, num_epochs=4, target_kl=None, demo_bc_coeff=1.0), demo_batch=batch)
    before = compute_demo_accuracy(network.get_action(batch[0], batch[1], deterministic=True), batch[2])
    for _ in range(3):
        stats = ppo.optimize(network, buffer)
    assert stats['charts/demo_bc_accuracy'] > before
    assert stats['charts/demo_bc_accuracy'] == pytest.approx(1.0)


def test_the_demo_accuracy_sample_does_not_change_the_update(monkeypatch):
    """A batch above ``DEMO_ACCURACY_ROWS`` has its accuracy read from a sample drawn by a generator of its own: the
    weights after three updates are those of the same updates reading every row."""
    from triforce import ppo as ppo_module

    def train(limit):
        monkeypatch.setattr(ppo_module, 'DEMO_ACCURACY_ROWS', limit)
        _seed()
        network = ZeldaPolicy(synthetic.observation_space(), SMALL)
        agent = PPO(PPOConfig(learning_rate=1e-3, num_epochs=4, target_kl=None, demo_bc_coeff=1.0),
                    demo_batch=_demo_batch())
        buffer = _filled_buffer(network)
        for _ in range(3):
            stats = agent.optimize(network, buffer)
        return torch.cat([p.detach().flatten() for p in network.parameters()]), stats['charts/demo_bc_accuracy']

    rows = _demo_batch()[2].shape[0]
    every, exact = train(rows)
    sampled, estimate = train(rows // 4)
    assert torch.equal(every, sampled)
    assert exact == pytest.approx(1.0) and 0.0 <= estimate <= 1.0


def test_demo_rows_with_any_duration_leave_the_duration_head_alone():
    """A demo duration of -1 (``demos.ANY_DURATION``) clones kind and direction; the duration head gets no gradient
    from those rows, and any predicted duration matches them."""
    _seed()
    network = ZeldaPolicy(synthetic.observation_space(), SMALL)
    obs, masks, targets = _demo_batch()
    out = network.evaluate(obs, masks, targets)
    assert torch.allclose(out.log_prob, sum(out.head_log_prob.values()))
    free = targets.clone()
    free[:, 2] = -1
    durations = network.duration_head.weight.detach().clone()
    ppo = PPO(PPOConfig(learning_rate=1e-3, num_epochs=4, target_kl=None, demo_bc_coeff=1.0, vf_coeff=0.0,
                        ent_coeff=0.0), demo_batch=(obs, masks, free))
    buffer = _filled_buffer(network)
    buffer.advantages.zero_()                  # no policy-gradient term: the demos alone move the weights
    for _ in range(3):
        stats = ppo.optimize(network, buffer)
    assert stats['charts/demo_bc_accuracy'] == pytest.approx(1.0)
    assert torch.equal(network.duration_head.weight, durations)
    other = targets.clone()
    other[:, 2] = (other[:, 2] + 1) % 4
    assert compute_demo_accuracy(other, free) == 1.0
    assert compute_demo_accuracy(other, targets) < 1.0


class _ReversedEvents:
    """A pool whose ``poll_events`` returns the envs' episodes in another order (another thread finished first)."""

    def __init__(self, pool):
        self.pool = pool

    def __getattr__(self, name):
        return getattr(self.pool, name)

    def poll_events(self):
        """The last env's episodes first; each env's still in step order (what a pool can produce)."""
        return sorted(self.pool.poll_events(), key=lambda e: -e['env'])


def test_collector_episodes_do_not_depend_on_completion_order():
    from triforce.plr import PrioritizedReplay  # pylint: disable=import-outside-toplevel
    episodes, weights = [], []
    for wrap in (lambda pool: pool, _ReversedEvents):
        _seed()
        network = ZeldaPolicy(synthetic.observation_space(), SMALL)
        collector = Collector(wrap(_bandit_pool(3)), 16, 0.99, 0.95)
        collector.collect(network, 'cpu')
        assert len({e['env'] for e in collector.episodes}) > 1
        episodes.append([(e['env'], e['job']) for e in collector.episodes])
        plr = PrioritizedReplay(['a', 'b'])
        for i, event in enumerate(collector.episodes):          # give the episodes start states to score
            event['info']['start_state'] = 'ab'[i % 2]
        plr.update(collector.buffer.jobs.numpy(), collector.buffer.advantages.numpy(), collector.episodes)
        weights.append(plr.weights())
    assert episodes[0] == episodes[1] == sorted(episodes[0], key=lambda e: e[0])
    assert weights[0] == weights[1]


@pytest.mark.parametrize('anneal,expected', [(0.5, [1.0, 1.0, 0.5, 0.0]), (0.0, [1.0] * 4),
                                             (1.0, [0.75, 0.5, 0.25, 0.0])])
def test_entropy_bonus_anneals_to_zero_over_the_last_share_of_iterations(anneal, expected):
    _seed()
    coeff = 0.02
    network = ZeldaPolicy(synthetic.observation_space(), SMALL)
    ppo = PPO(PPOConfig(target_steps=8, num_epochs=1, ent_coeff=coeff, ent_anneal=anneal))
    charted = []
    ppo.train(network, _bandit_pool(), iterations=4, callback=lambda result: charted.append(
        result.stats['charts/ent_coeff']))
    assert charted == pytest.approx([coeff * share for share in expected])


def _shift_networks():
    from triforce.nets.beamshift import BeamShift
    from triforce.nets.hitshift import HitShift

    from .networks import random_network
    from .test_hitshift import _hitnet
    return {'hitnet': lambda: _hitnet(8),
            'hitshift': lambda: HitShift.of(random_network(7, sharpen=3.0), _hitnet(8), 4.0),
            'beamshift': lambda: BeamShift.of(HitShift.of(random_network(7, sharpen=3.0), _hitnet(8), 4.0),
                                              _hitnet(9), 4.0)}


@pytest.mark.parametrize('arch', ['hitnet', 'hitshift', 'beamshift'])
def test_a_lab_networks_minibatch_runs_once_for_the_ppo_and_the_teacher_terms(monkeypatch, arch):
    """Perf56 (docs/performance.md "Where a lab training's time goes"): a lab network's minibatch is run once for the
    PPO terms and the teacher's KL (``minibatch_forward``, ``LabNet.evaluate_and_joint``; the shift networks add the
    mask their heads read, the review's P1); the values, the joint log-probs and the gradients are the two forwards'
    (``TRIFORCE_PPO_SHARED_HEADS=0``, as before) within float rounding, for rows with one legal kind and rows whose
    kind has a sub-head masked whole."""
    from triforce.ppo import SHARED_HEADS_ENV, joint_kl, minibatch_forward

    from .test_hitnet import _obs
    network = _shift_networks()[arch]().train()
    rows = 8
    obs = _obs(rows, 3)                     # a rollout's rows: no mask among the observations
    masks = torch.ones(rows, 11 + 11 * 8 + 11 * 4, dtype=torch.bool)
    masks[:2, 1:11] = False                 # one legal kind
    masks[2:4, 11 + 8 * 5: 11 + 8 * 6] = False                      # kind 5's directions masked whole
    masks[4:6, 11 + 88 + 4 * 6: 11 + 88 + 4 * 7] = False            # kind 6's durations masked whole
    masks[6:, [3, 7]] = False
    with torch.no_grad():
        actions = network.evaluate(obs, masks, deterministic=True).actions
    teacher = torch.log_softmax(torch.randn(rows, 352, generator=torch.Generator().manual_seed(1)), dim=-1)

    def step(shared):
        monkeypatch.setenv(SHARED_HEADS_ENV, '1' if shared else '0')
        copy_ = copy.deepcopy(network)
        out, joint_of = minibatch_forward(copy_, obs, masks, actions)
        joint = joint_of()
        legal = torch.where(torch.isfinite(joint.detach()), teacher, -torch.inf)
        loss = -out.log_prob.mean() + out.value.pow(2).mean() - out.entropy.mean() + joint_kl(
            legal - torch.logsumexp(legal, dim=-1, keepdim=True), joint)
        loss = loss + sum(value.mean() for value in out.aux.values())
        assert torch.isfinite(loss)
        loss.backward()
        return out, joint, {name: p.grad.clone() for name, p in copy_.named_parameters() if p.grad is not None}

    (shared, joint_a, grads_a), (twice, joint_b, grads_b) = step(True), step(False)
    for name in ('log_prob', 'entropy', 'value'):
        assert torch.equal(getattr(shared, name), getattr(twice, name)), name
    assert shared.aux.keys() == twice.aux.keys() and shared.aux
    assert all(torch.equal(shared.aux[k], twice.aux[k]) for k in shared.aux) and torch.equal(joint_a, joint_b)
    assert grads_a.keys() == grads_b.keys() and grads_a
    for name, grad in grads_a.items():      # float32 sums in another order: within 1e-4 of the gradient's scale
        assert (grad - grads_b[name]).abs().max() <= 1e-4 * grads_b[name].abs().max() + 1e-7, name


@pytest.mark.parametrize('arch', ['hitnet', 'hitshift', 'beamshift'])
def test_a_teachers_labels_take_one_forward(arch):
    """``LabNet.joint_and_value`` (a teacher's labels, ``lab.collect.Teachers.label``): the joint log-probs and the
    value of the two forwards, bit for bit; the shift networks add their mask. (The value's reference is
    ``evaluate``'s: ``BeamShift.get_value`` over a ``HitShift`` raises without the mask, as it always did.)"""
    from .test_hitnet import _obs
    network = _shift_networks()[arch]().eval()
    obs = _obs(6, 5)
    masks = torch.ones(6, 11 + 11 * 8 + 11 * 4, dtype=torch.bool)
    masks[:2, 1:11] = False
    with torch.no_grad():
        joint, value = network.joint_and_value(obs, masks)
        assert torch.equal(joint, network.joint_log_probs(obs, masks))
        assert torch.equal(value, network.evaluate(obs, masks).value)


def _rehearsal_cache(path, rows: int):
    """A distillation cache of ``rows`` random rows in the native layout (the shift tests' observations)."""
    import json

    from .test_hitnet import _obs
    obs = _obs(rows, 11)
    fields = []
    path.mkdir()
    for key, value in obs.items():
        np.save(path / f'obs_{key}.npy', value.numpy())
        fields.append(f'obs/{key}')
    np.save(path / 'action_mask.npy', np.ones((rows, 143), dtype=bool))
    np.save(path / 'teacher_joint.npy', torch.log_softmax(torch.randn(rows, 352), -1).numpy().astype(np.float16))
    np.save(path / 'key.npy', np.zeros(rows, dtype=np.uint8))
    (path / 'cache.json').write_text(json.dumps({'keys': ['a@d3first'], 'fields': fields + ['action_mask',
                                                                                             'teacher_joint']}))


def test_an_update_with_one_forward_trains_as_the_two_forwards(tmp_path, monkeypatch):
    """``PPO.optimize`` end to end (the teacher term with per-row weights, rehearsal, the hit head), from the same
    seed with one forward a minibatch and with two (``TRIFORCE_PPO_SHARED_HEADS=0``): the same losses and the same
    weights after the update, within float rounding."""
    from triforce.lab.auxiliary import AuxLoss
    from triforce.lab.rehearse import Rehearsal
    from triforce.ppo import SHARED_HEADS_ENV

    from .test_hitnet import _obs
    _rehearsal_cache(tmp_path / 'cache', 64)
    rows = 32
    gen = torch.Generator().manual_seed(2)
    network = _shift_networks()['hitnet']().train()
    with torch.no_grad():
        actions = network.evaluate(_obs(rows, 4), torch.ones(rows, 143, dtype=torch.bool), deterministic=True).actions
    batch = {'obs': _obs(rows, 4), 'masks': torch.ones(rows, 143, dtype=torch.bool), 'actions': actions,
             'logprobs': -torch.rand(rows, generator=gen), 'values': torch.randn(rows, generator=gen),
             'advantages': torch.randn(rows, generator=gen), 'returns': torch.randn(rows, generator=gen),
             'teacher_joint': torch.log_softmax(torch.randn(rows, 352, generator=gen), -1),
             'teacher_weight': torch.rand(rows, generator=gen), 'health_lost': (torch.rand(rows, generator=gen) > 0.7)
             .float(), 'blocked': torch.zeros(rows, dtype=torch.bool), 'hits': torch.zeros(rows, dtype=torch.long),
             'frames': torch.full((rows,), 12.0)}

    class Batch:
        def __init__(self):
            self.rows = rows

        @staticmethod
        def flatten(device):    # pylint: disable=unused-argument
            return batch

    def update(shared):
        monkeypatch.setenv(SHARED_HEADS_ENV, '1' if shared else '0')
        torch.manual_seed(9)
        copy_ = copy.deepcopy(network)
        ppo = PPO(PPOConfig(target_steps=rows, num_epochs=2, minibatches=2, target_kl=None, kl_rollback=None))
        ppo.teacher_coeff, ppo.rehearsal_coeff = 1.0, 3.0
        ppo.aux_losses = [AuxLoss.parse('hit=hit:0.5')]
        ppo.rehearsal = Rehearsal(tmp_path / 'cache', ['a@d3first'], 64, seed=1)
        stats = ppo.optimize(copy_, Batch())
        return stats, copy_.state_dict()

    (stats_a, weights_a), (stats_b, weights_b) = update(True), update(False)
    assert stats_a['losses/updates'] == stats_b['losses/updates'] == 4
    for key in ('losses/teacher_kl', 'losses/rehearse_kl', 'losses/policy_loss', 'losses/value_loss', 'losses/aux_hit'):
        assert stats_a[key] == pytest.approx(stats_b[key], rel=1e-4, abs=1e-6), key
    for name, value in weights_a.items():
        assert torch.allclose(value, weights_b[name], rtol=1e-4, atol=1e-6), name


@pytest.mark.parametrize('sync', [False, True])
def test_each_rollout_runs_beside_the_update_or_after_it(monkeypatch, sync):
    """``TRIFORCE_PPO_SYNC=1`` (a measurement): each rollout starts once the update before it ended; off (the
    default), the next rollout plays during the update. Either way exactly one rollout an iteration, and the update's
    seconds reported."""
    from triforce.ppo import SYNC_ENV
    if sync:
        monkeypatch.setenv(SYNC_ENV, '1')
    _seed()
    network = ZeldaPolicy(synthetic.observation_space(), SMALL)
    ppo = PPO(PPOConfig(target_steps=8, num_epochs=1))
    pool = _bandit_pool()
    events = []
    rollout, optimize = pool.rollout, ppo.optimize

    def rolled(*args, **kwargs):
        events.append('rollout')
        return rollout(*args, **kwargs)

    def updated(*args, **kwargs):
        events.append('update')
        return optimize(*args, **kwargs)
    monkeypatch.setattr(pool, 'rollout', rolled)
    monkeypatch.setattr(ppo, 'optimize', updated)
    seconds = []
    ppo.train(network, pool, iterations=3, callback=lambda r: seconds.append(r.stats['charts/optimize_seconds']))
    assert events.count('rollout') == 3 and events.count('update') == 3 and len(seconds) == 3
    assert all(s >= 0 for s in seconds)
    if sync:                    # overlapped, a rollout's thread and the update race to note themselves
        assert events == ['rollout', 'update'] * 3

"""The hit aid, a teacher aid (`+hits:K:S:R:A:N`; docs/rust-actor.md "The hit aid"): a served network's play with it,
its records and replays, and the tools that refuse it."""

import pytest
import torch

from triforce import _native, nets, registry, replay
from triforce.eval_batch import BatchError, build_parser, check_teacher_aids

from .conftest import require_state
from .networks import native_spec, random_network
from .test_hitnet import SMALL

BASE = 'temperature:0.75+relax:16'


def _served():
    torch.manual_seed(4)
    network = nets.create('hitnet', native_spec(), feed=True, **SMALL).eval()
    with torch.no_grad():
        for param in network.parameters():
            param.add_(0.05 * torch.randn_like(param))
    return network.to_native()


def _play(states_dir, policy, act, seeds=range(6), record=None):
    """``policy``'s episodes from 0x5a W (the Zora's shots and the Moblins: Link is hit): eval records by seed, the
    replays, and the plays as the pool kept them."""
    config = _native.SpecialistConfig.load('ow-zora').replace(max_steps=60)
    jobs = [(str(require_state('0_5aw_0')), seed) for seed in seeds]
    task = _native.EvalTask(config, jobs, states_dir=str(states_dir))
    with _native.EnvPool(task, num_envs=2, threads=2, seed=0, record=record) as pool:
        pool.play([policy], act=act, record='actions')
        assert pool.wait_idle(timeout=120)
        events, plays = pool.poll_events(), pool.poll_plays()
    return ({e['record']['seed']: e['record'] for e in events if e['type'] == 'eval'},
            [e['data'] for e in events if e['type'] == 'replay'], plays)


def _foresight(record):
    return [v['decisions'].pop('foresight') for v in record['visits'] if 'foresight' in v['decisions']]


def test_the_act_mode_carries_it_and_the_chain_tools_refuse_it(states_dir):
    act = f'{BASE}+hits:16:4:0.25:8:16'
    assert registry.parse_act(act) == act and registry.teacher_aid_act(act)
    assert not registry.teacher_aid_act(registry.PLAN_ACT)
    for given, refused in (([], 'give --teacher-aid'), (['--teacher-aid'], None)):
        args = build_parser().parse_args(['x', '--evaluate', f'ow-zora:ckpt.pt --act {act}', *given])
        if refused is None:
            check_teacher_aids(args)
        else:
            with pytest.raises(BatchError, match=refused):
                check_teacher_aids(args)
    with pytest.raises(BatchError, match="a chain doesn't carry"):
        check_teacher_aids(build_parser().parse_args(['x', '--teacher-aid', '--chain', f'd3: --act {act}']))
    task = _native.ChainTask(['ow-moblin', 'ow-zora'], 'd2first', seeds=[0], start_from=str(require_state('0_5aw_0')),
                             max_steps=20, states_dir=str(states_dir))
    with _native.EnvPool(task, num_envs=1, seed=0) as pool, pytest.raises(Exception, match='teacher aid'):
        pool.play([random_network(1).to_native(), random_network(4).to_native()], act=act)
        pool.wait_idle(timeout=60)


def test_trying_only_the_draw_leaves_the_play_as_it_was(states_dir):
    policy = random_network(4).to_native()
    plain, _, _ = _play(states_dir, policy, BASE)
    tried, _, _ = _play(states_dir, policy, f'{BASE}+hits:1:2:0:16:0')
    found = [f for record in tried.values() for f in _foresight(record)]
    assert tried == plain
    assert sum(f['outcomes'][1] for f in found) == 0 and sum(f['outcomes'][2] for f in found) > 0


def test_a_served_network_plays_with_it_and_its_replays_verify(states_dir):
    record = replay.record_options(replay.meta('eval', []))
    records, replays, plays = _play(states_dir, _served(), f'{BASE}+hits:16:2:0:8:16', record=record)
    found = [f for record in records.values() for f in _foresight(record)]
    replaced = [r for f in found for r in f['replaced']]
    assert replaced and sum(f['outcomes'][1] for f in found) == len(replaced)
    for _, refused, refused_lp, rank, taken, taken_lp, hearts in replaced:
        assert refused != taken and refused_lp <= 0 and taken_lp <= 0 and rank >= 0 and hearts > 0
    # A replaced decision reports the state's value and entropies as any other does.
    for play in plays:
        assert (play['value'] != 0).all() and (play['act_entropy'] > 0).all() and (play['act_log_prob'] < 0).all()
    assert len(replays) == len(records)
    for data in replays:
        assert _native.replay_verify(data)['frames'] > 0

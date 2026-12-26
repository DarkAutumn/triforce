"""The spoil aid, a teacher aid at labelling time (docs/spoil-aid.md; the lead, Dec 22): the label edit, the
recorder's arrays, and rows identical to a recording without it where no weapon bomb is live."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from triforce import _native, registry
from triforce.lab.record import spoil_label
from triforce.rollout_buffer import RolloutBuffer

from .conftest import REPO_STATES_DIR, require_rom, require_state
from .networks import random_network

ROWS = ('actions', 'logp_ent_val', 'rewards', 'frames', 'health_lost', 'hits', 'blocked', 'dones', 'masks')


def test_the_label_takes_the_vetoed_swings_out_and_renormalises_the_rest():
    joints = _native.SPOIL_AID_JOINTS
    assert len(joints) == 20 and len(set(joints)) == 20
    probs = torch.full((3, 352), 0.0)
    probs[:, joints[3]] = 0.6                                   # SWORD E
    probs[:, joints[2]] = 0.1                                   # SWORD W
    probs[:, 0] = 0.3                                           # a MOVE
    joint = torch.where(probs > 0, probs.log(), torch.full((), float('-inf')))
    vetoed = torch.tensor([0, 1 << 3, (1 << 3) | (1 << 2)])
    labels, mass = spoil_label(joint, vetoed)
    assert torch.equal(labels[0], joint[0]) and mass[0] == 0, "no veto: the row untouched"
    assert labels[1, joints[3]] == float('-inf') and mass[1] == pytest.approx(0.6)
    assert labels[1].exp().sum() == pytest.approx(1.0)
    assert labels[1, joints[2]].exp() == pytest.approx(0.25) and labels[1, 0].exp() == pytest.approx(0.75)
    assert labels[2, 0].exp() == pytest.approx(1.0) and mass[2] == pytest.approx(0.7)


def test_the_act_mode_carries_it_and_the_chain_tools_refuse_it():
    assert registry.parse_act('temperature:0.5+relax:16+spoil') == 'temperature:0.5+relax:16+spoil'
    assert registry.teacher_aid_act('temperature:0.5+relax:16+spoil')
    assert not registry.teacher_aid_act('temperature:0.5') and not registry.teacher_aid_act('model')


def _pool(tmp_path, name, bombs=None, seed=1):
    """A darknut room (2.0.5.1's Olive Garden neighbour, d2first's 3x5b), two envs; ``bombs``: the family's items mode."""
    require_state('3_5bs_0')
    config = _native.SpecialistConfig.load('darknut').replace(state_routes=['d2first'], start_states=['3_5bs_0'],
                                                              max_steps=60)
    if bombs is not None:
        d = config.to_dict()
        d['items']['bombs'] = bombs
        config = _native.SpecialistConfig.from_json(json.dumps(d))
    task = _native.TrainTask(config, str(tmp_path / name), states_dir=str(REPO_STATES_DIR))
    return _native.EnvPool(task, num_envs=2, threads=2, seed=seed)


def _rollout(tmp_path, name, policy, spoil=None, bombs=None, steps=64):
    with _pool(tmp_path, name, bombs) as pool:
        buffer = RolloutBuffer(steps, pool.num_envs, pool.obs_spec, 0.99, 0.95, spoil=spoil is not None)
        extra = {} if spoil is None else {'spoil_aid': spoil}
        assert pool.rollout([policy], steps, buffer.rollout_buffers(), **extra) == 2
    return buffer


def test_with_no_weapon_bomb_the_aid_leaves_every_row_as_it_was(tmp_path):
    native = random_network(7).to_native()
    plain = _rollout(tmp_path, 'plain', native, bombs='never')
    aided = _rollout(tmp_path, 'aided', native, spoil='act', bombs='never')
    for name in ROWS:
        assert torch.equal(getattr(plain, name), getattr(aided, name)), name
    for key, value in plain.observation.items():
        assert torch.equal(value, aided.observation[key]), key
    assert not aided.spoil_judged.any() and not aided.spoil_vetoed.any() and not aided.spoil_replaced.any()
    assert plain.spoil_vetoed is None


def test_labelling_judges_without_changing_the_play(tmp_path):
    native = random_network(11).to_native()
    plain = _rollout(tmp_path, 'plain', native, bombs='free')
    labelled = _rollout(tmp_path, 'labelled', native, spoil='label', bombs='free')
    for name in ROWS:
        assert torch.equal(getattr(plain, name), getattr(labelled, name)), name
    assert not labelled.spoil_replaced.any()
    assert ((labelled.spoil_vetoed & ~labelled.spoil_judged) == 0).all(), "only what was judged is vetoed"
    assert ((labelled.spoil_frames > 0) == (labelled.spoil_judged != 0)).all()
    assert (labelled.spoil_left <= 0.02 + 1e-6).all(), "a label leaves under 2% of its row unjudged"


def test_the_rollout_refuses_an_unknown_aid(tmp_path):
    native = random_network(3).to_native()
    with _pool(tmp_path, 'bad') as pool:
        buffer = RolloutBuffer(8, pool.num_envs, pool.obs_spec, 0.99, 0.95, spoil=True)
        with pytest.raises(ValueError, match="'label' or 'act'"):
            pool.rollout([native], 8, buffer.rollout_buffers(), spoil_aid='always')
    assert np.asarray(_native.SPOIL_AID_JOINTS).max() < 352


# --- The aid refuses what the reward charges (the lead, Dec 22) ---

FIXTURES = Path(__file__).parent / 'fixtures' / 'spoil_aid'
SWINGS = ('SWORD', 'BEAMS', 'ARROW')


def _darknut_env():
    from triforce.lab.collect import task_yaml
    from triforce.specialist import load_specialist
    fields = load_specialist(task_yaml('darknut@d3first')).to_dict()
    fields.update(ram_randomization={}, curriculum={'enabled': False})
    config = _native.SpecialistConfig.from_json(json.dumps(fields))
    return _native.Env(config, strict_actions=False, explicit_starts=True, exact_starts=True)


def _replayed(name, tmp_path):
    """A teacher's arrival replay (of the spoil aid's deciding test, docs/spoil-aid.md) played again through the
    training env, decision for decision, RAM checked equal to the replay's before each: yields (env, decision,
    action) before the action is stepped; the caller steps it."""
    data = (FIXTURES / name).read_bytes()
    replay = _native.Replay(data)
    decisions = replay.decisions() if callable(replay.decisions) else replay.decisions
    frames = [int(f) for f in decisions['frame']]
    labels = [c['chosen'][0] for c in replay.choices(1)]
    states = replay.states() if callable(replay.states) else replay.states
    edits = (replay.edits() if callable(replay.edits) else replay.edits).tolist()
    state = tmp_path / f'{name}.state'
    state.write_bytes(bytes(_native.state_poke(bytes(states[0]['state']), [(int(e[1]), int(e[3])) for e in edits
                                                                              if e[0] == 0])))
    env = _darknut_env()
    env.reset(seed=1, options={'start_state': str(state)})
    player = _native.ReplayPlayer(data)
    player.seek(frames[0])
    for n, (frame, action) in enumerate(zip(frames, labels)):
        if player.frame < frame:
            player.step(frame - player.frame, False)
        assert bytes(player.ram()) == bytes(env.state.ram), f"{name}: the env left the replay at decision {n}"
        yield env, n, action


@pytest.mark.parametrize('name', ['5x05-aided-00003051.tfreplay', '5x05-plain-00003080.tfreplay',
                                  '3x59-plain-00003060.tfreplay'])
def test_every_swing_the_reward_charges_the_aid_vetoes(name, tmp_path):
    """On recorded decisions, the aid's verdict is a superset of the swing-step charge: every swing paid
    `penalty-bomb-spoiled` on its own step (no bomb settled on it: a settlement pays the same term) was vetoed."""
    require_rom()
    charged = 0
    for env, n, action in _replayed(name, tmp_path):
        live = any(env.state.ram[0xAC + s] in (0x12, 0x13) for s in (0x10, 0x11))
        explained = env.spoil_explain(action) if live and action.split()[0] in SWINGS else None
        ended = len(env.bombs['ended'])
        _, _, term, trunc, info = env.step(action)
        paid = dict(info.get('rewards') or []).get('penalty-bomb-spoiled', 0.0)
        if explained is not None and paid < 0 and len(env.bombs['ended']) == ended:
            charged += 1
            assert explained['charged'] and explained['vetoed'], f"decision {n} {action}: {explained}"
        if term or trunc:
            break
    assert charged > 0, "the replay holds a charged swing"


def test_a_swing_charged_where_the_bomb_spoils_anyway_is_vetoed(tmp_path):
    """5x05 E, decision 14 of an aided arrival (the aid before the charge rule): the SWORD W strikes a target the bomb
    would have caught with no swing, and the reward charges it on its step; the WAIT window spoils the bomb all the
    same (another target misses), so the bomb-level rule let it through. The charge alone vetoes it now."""
    require_rom()
    for env, n, action in _replayed('5x05-aided-00003051.tfreplay', tmp_path):
        if n == 14:
            assert action == 'SWORD W'
            explained = env.spoil_explain(action)
            assert explained['candidate'] and explained['charged'] and explained['vetoed'], explained
            assert not (explained['window_spoils'] and not explained['wait_spoils']), "the bomb-level rule alone misses it"
            return
        env.step(action)
    pytest.fail('decision 14 not reached')

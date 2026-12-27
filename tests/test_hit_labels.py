"""The hit aid in a recording, a teacher aid (docs/rust-actor.md "In a recording"): which rows its labels are edited in, the
verdicts held back until a visit's end is known, and a student's play that it leaves alone."""

import json

import pytest
import torch

from triforce import _native
from triforce.lab.record import hit_label, hit_options, parse_args, settled
from triforce.rollout_buffer import RolloutBuffer
from triforce.zelda_enums import ActionKind

from .conftest import REPO_STATES_DIR, require_state
from .networks import random_network, scripted

NEVER = float('-inf')


def _verdicts(rows: int, **given) -> dict:
    """A batch of ``hit_label``'s verdicts over four actions: nothing refused in a visit that ended well."""
    batch = {name: torch.zeros(rows, 4, dtype=torch.bool) for name in ('hit_refused', 'hit_wrong', 'hit_clean')}
    batch.update(hit_sure=torch.zeros(rows, dtype=torch.bool), hit_edits=torch.ones(rows, dtype=torch.bool),
                 visit_won=torch.ones(rows, dtype=torch.bool))
    return {**batch, **{name: torch.tensor(value, dtype=torch.bool) for name, value in given.items()}}


def test_only_a_visit_that_ended_well_teaches_and_no_wrong_door_is_fed():
    joint = torch.tensor([[0.5, 0.3, 0.15, 0.05]]).log().repeat(4, 1)
    labels, mass = hit_label(joint, _verdicts(4, hit_refused=[[1, 0, 0, 0]] * 3 + [[0, 0, 0, 0]],
                                              hit_wrong=[[0, 0, 1, 0]] * 2 + [[0, 0, 0, 0], [0, 0, 1, 0]],
                                              visit_won=[1, 0, 1, 1], hit_edits=[1, 1, 1, 0]))
    assert labels[0].exp().tolist() == pytest.approx([0, 0.3 / 0.35, 0, 0.05 / 0.35])
    assert labels[2].exp().tolist() == pytest.approx([0, 0.6, 0.3, 0.1])
    for row in (1, 3):          # a lost visit; nothing refused
        assert torch.equal(labels[row], joint[row]) and mass[row] == 0
    assert mass[[0, 2]].tolist() == pytest.approx([0.65, 0.5])


def test_a_teacher_sure_of_the_hit_is_taught_its_clean_actions_alone():
    joint = torch.tensor([[0.99, 0.004, 0.003, 0.003]]).log().repeat(2, 1)
    labels, mass = hit_label(joint, _verdicts(2, hit_refused=[[1, 0, 0, 0]] * 2, hit_sure=[1, 1], hit_edits=[1, 0],
                                              hit_clean=[[0, 1, 1, 0], [0, 0, 0, 0]]))
    assert labels[0].exp().tolist() == pytest.approx([0, 4 / 7, 3 / 7, 0], abs=1e-5), "what cost in one future goes too"
    assert torch.equal(labels[1], joint[1]) and mass[1] == 0, "nothing clean was found: the teacher's own"


def test_a_shard_waits_for_the_end_of_its_visits():
    def shard(jobs, ended):
        return {'job': torch.tensor(jobs)}, [{'job': j, 'info': {'outcome': o, 'start_state': f's{j}'}} for j, o in ended]
    given = [shard([1, 1, 2], [(1, 'success')]), shard([2, 2, 3], []),
             shard([2, 3, 4], [(2, 'soft-failure'), (3, 'success')])]
    taken = []

    def shards():
        for one in given:
            taken.append(len(taken))
            yield one
    out = settled(shards())
    first, events = next(out)
    assert len(taken) == 3, "visit 2 is open until the third shard"
    assert first['visit_won'].tolist() == [True, True, False] and events[0]['job'] == 1
    assert first['visit_start'] == ['s1', 's1', 's2'], "visit 2's start, from the third shard"
    rest = [batch for batch, _ in out]
    assert [batch['visit_won'].tolist() for batch in rest] == [[False, False, True], [False, True, False]]
    assert rest[1]['visit_start'] == ['s2', 's3', None]


def _rollout(tmp_path, name, aid=None, steps=64):
    require_state('3_5bs_0')
    config = _native.SpecialistConfig.load('darknut').replace(state_routes=['d2first'], start_states=['3_5bs_0'],
                                                              max_steps=60, harvested_fraction=0.0)
    task = _native.TrainTask(config, str(tmp_path / name), states_dir=str(REPO_STATES_DIR))
    with _native.EnvPool(task, num_envs=2, threads=2, seed=1) as pool:
        buffer = RolloutBuffer(steps, 2, pool.obs_spec, 0.99, 0.95, hit=aid is not None)
        extra = {} if aid is None else {'hit_aid': aid}
        pool.rollout([random_network(7).to_native()], steps, buffer.rollout_buffers(), **extra)
    return buffer


def test_labelling_judges_the_teachers_actions_and_leaves_the_play_alone(tmp_path):
    aid = {'aid': 'hits:16:4:0.25:8:16', 'act': False, 'plain': [], 'teacher': random_network(3).to_native()}
    certain = _rollout(tmp_path, 'certain', {**aid, 'teacher': scripted('WAIT 8').to_native()})
    joints = torch.nn.functional.one_hot(certain.actions @ torch.tensor([32, 4, 1]), 352).bool()
    plain_rows = certain.masks[:, :-1, ActionKind.WAIT] & ~certain.hit_sure      # refused, its other choices are tried
    others = (certain.hit_judged & ~joints)[plain_rows].nonzero()[:, 1]
    assert len(others) and (others // 32 == ActionKind.WAIT).all(), "a sure teacher's one action, and the student's own"
    plain, labelled = _rollout(tmp_path, 'plain'), _rollout(tmp_path, 'labelled', aid)
    for name in ('actions', 'logp_ent_val', 'rewards', 'frames', 'health_lost', 'dones', 'masks'):
        assert torch.equal(getattr(plain, name), getattr(labelled, name)), name
    for key, value in plain.observation.items():
        assert torch.equal(value, labelled.observation[key]), key
    assert labelled.hit_refused.any() and not (labelled.hit_refused & ~labelled.hit_judged).any()
    assert ((labelled.hit_frames > 0) == labelled.hit_judged.any(dim=2)).all() and not labelled.hit_replaced.any()
    acting = _rollout(tmp_path, 'acting', {**aid, 'act': True, 'teacher': None})
    assert acting.hit_replaced.any()
    taken = torch.nn.functional.one_hot(acting.actions @ torch.tensor([32, 4, 1]), 352).bool()
    assert not (acting.hit_refused & taken)[acting.hit_replaced].any(), "no refused action takes a refused one's place"
    off = _rollout(tmp_path, 'off', {**aid, 'plain': [(3, 0x5b, False)]})
    plain_room = off.observation['room_id'][:, :-1].reshape(2, -1) == 3 * 256 + 0x5b
    assert plain_room.any() and not off.hit_judged.any(dim=2)[plain_room].any()


def test_the_rollout_refuses_what_is_no_hit_aid(tmp_path):
    for aid in ({'aid': 'plan:4:2'}, {'act': True}, {'aid': 'hits:16:4:0.25:8:16', 'share': 1}):
        with pytest.raises(ValueError, match='hit_aid'):
            _rollout(tmp_path, json.dumps(aid)[:8].strip('{"'), aid, steps=8)


def test_the_rooms_left_plain_are_named_as_the_owner_names_them():
    def options(*more):
        return hit_options(parse_args(['--families', 'zol', '--out', 'x', *more]))
    assert options() is None
    assert options('--hit-aid')['plain'] == [(7, 0x0d, False), (7, 0x2a, False)]
    assert options('--hit-aid', '--hit-aid-sure-plain', '7x0c', '9x4fc')['sure_plain'] == [(7, 0x0c, False), (9, 0x4f, True)]

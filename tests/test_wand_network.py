"""The 100% network with the magic wand (docs/wand-action.md): an any% network widened to it plays as it did but for the
wand's share of its swings, its checkpoints carry schemas of their own, and neither kind of network is taken for the
other: not by a task, a teacher's labels, or a demonstration file.  Any%'s networks and files know nothing of it."""

import numpy as np
import pytest
import torch

from triforce import _native, demos, nets, registry
from triforce.actions import FORM_KINDS, NUM_DIRECTIONS, NUM_KINDS, SWORD_FORMS
from triforce.lab import collect, recipe
from triforce.lab.recipe import Refused
from triforce.model import MASK_KEY, WAND_KEY
from triforce.nets.base import factored_joint
from triforce.nets.hitnet import sampled_share
from triforce.repair import Run, Seen, repair, untrained

SMALL = {'d_model': 128, 'layers': 1, 'link_out': 32, 'hidden_dim': 32, 'depth': 1, 'hit_dim': 32, 'hit_depth': 1,
         'feed': True}
GROUPS = ['type', 'features', 'rel']
SWINGS = sorted(int(k) for k in FORM_KINDS)
ROWS = 16


class _Task:
    """A task's config as the checks read it."""

    def __init__(self, wand: bool, name: str = 'darknut'):
        self.name = name
        self._items = {'wand': True} if wand else {}

    def to_dict(self):
        return {'items': self._items, 'obs': {'threat': False, 'chase': False}}


class _Family:
    def __init__(self, wand: bool, key: str = 'darknut'):
        self.key, self.config = key, _Task(wand, key)


def _obs(wand: bool = True, seed: int = 0) -> dict:
    draw = torch.Generator().manual_seed(seed)
    out = {}
    for key, spec in recipe.layout({'tokens': ['wand'] if wand else []}).items():
        shape = (ROWS, *spec['shape'])
        out[key] = (torch.randint(0, spec['vocab'], shape, generator=draw) if spec['vocab']
                    else torch.rand(shape, generator=draw))
    out['entity_features'][..., 0] = 1.0
    out[MASK_KEY] = torch.ones(ROWS, _native.MASK_SIZE, dtype=torch.bool)
    return out


def _mask(forms) -> torch.Tensor:
    """Every kind and direction, the swings with ``forms`` of the third head's slots."""
    mask = torch.ones(ROWS, _native.MASK_SIZE, dtype=torch.bool)
    for kind in SWINGS:
        at = NUM_KINDS + NUM_KINDS * NUM_DIRECTIONS + 4 * kind
        mask[:, at:at + 4] = torch.tensor([slot in forms for slot in range(4)])
    return mask


@pytest.fixture(name='parent')
def _parent():
    torch.manual_seed(2)
    network = recipe.create_network('hitnet', {**SMALL, 'tokens': GROUPS})
    with torch.no_grad():
        for weight in network.parameters():
            weight.add_(0.05 * torch.randn_like(weight))
        network.duration_head.weight.mul_(200)      # raw slots 2 and 3 as far off as a landed network's
    return network.eval()


@pytest.mark.parametrize('share', [None, 0.02, 0.4])
def test_a_widened_network_is_its_parent_but_for_the_wand_s_share_of_its_swings(parent, share):
    """The wand masked: every output the parent's, bit for bit, whatever the new keys hold.  Offered: what plays as that
    share of the swings (``sampled_share``) in every kind and state, whatever the parent's raw slots say; split between
    plain and split as the parent
    does; alone, with the sword blocked, the same split."""
    arch = {'tokens': [*GROUPS, 'wand'], **({} if share is None else {'wand_share': share})}
    wide, added = recipe.widen_loaded(parent, 'hitnet', arch)
    assert added == ['wand'] and wide.config['wand_share'] == (share or 0.1)
    obs = _obs()
    with torch.no_grad():
        (a, _), (b, _) = parent.heads(obs), wide.eval().heads(obs)
    assert torch.equal(a.kind, b.kind) and torch.equal(a.direction, b.direction) and torch.equal(a.value, b.value)
    assert torch.equal(a.aux['hit'], b.aux['hit'])
    others = [k for k in range(NUM_KINDS) if k not in SWINGS]
    assert torch.equal(a.duration[:, others], b.duration[:, others])
    assert torch.equal(a.duration[..., :SWORD_FORMS], b.duration[..., :SWORD_FORMS])
    for forms in ((0,), (0, 1)):
        assert torch.equal(factored_joint(a, _mask(forms)), factored_joint(b, _mask(forms)))
    every = torch.softmax(b.duration[:, SWINGS], -1)
    assert torch.allclose(every[..., SWORD_FORMS:].sum(-1), torch.tensor(sampled_share(share or 0.1)), atol=1e-5)
    own = torch.softmax(b.duration[:, SWINGS, :SWORD_FORMS], -1)
    assert torch.allclose(torch.softmax(b.duration[:, SWINGS, SWORD_FORMS:], -1), own, atol=1e-5)


def test_the_wand_s_head_and_inputs_learn(parent):
    """A loss on the wand's odds moves the head and, the head's weight no longer 0, the two keys' columns."""
    wide, _ = recipe.widen_loaded(parent, 'hitnet', {'tokens': [*GROUPS, 'wand']})
    optimizer = torch.optim.Adam(wide.train().parameters(), lr=1e-3)
    for _ in range(2):
        optimizer.zero_grad()
        heads, _ = wide.heads(_obs())
        (heads.duration[:, SWINGS, SWORD_FORMS:] - 1).pow(2).mean().backward()
        optimizer.step()
    assert (wide.wand_head.weight != 0).any()
    for name, key, start, width in wide.raw_inputs():
        if key in _native.WAND_OBS_SPEC:
            assert (dict(wide.named_parameters())[name][:, start:start + width] != 0).any(0).all(), (name, key)


def test_the_act_rule_plays_the_wand_at_its_share(parent):
    """The share is what is played, not what is sampled: the project's act rule squares the odds between two actions, so
    a network that sampled 10% would play 1.2%.  Under the rule itself, over whole joint distributions: `wand_share` of
    the swings played, 25% of those sampled at the default 10%; and with the wand offered a kind that swings keeps 0.625
    of its weight against the kinds that don't."""
    assert registry.DEFAULT_ACT.startswith('temperature:0.5+')
    wide, _ = recipe.widen_loaded(parent, 'hitnet', {'tokens': [*GROUPS, 'wand']})
    with torch.no_grad():
        heads = wide.eval().heads(_obs())[0]
    kinds, forms = np.divmod(np.arange(NUM_KINDS * NUM_DIRECTIONS * 4), NUM_DIRECTIONS * 4)
    swings, wand = np.isin(kinds, SWINGS), forms % 4 >= SWORD_FORMS
    weight = {}
    for offered in ((0, 2), (0,)):
        joint = factored_joint(heads, _mask(offered))
        for row in joint[:4]:
            sampled, played = (_native.act_probabilities(mode, row.tolist()) for mode in ('sample', registry.DEFAULT_ACT))
            weight.setdefault(offered, []).append(played[swings].sum() / played[~swings].sum())
            if 2 in offered:
                assert sampled[swings & wand].sum() / sampled[swings].sum() == pytest.approx(0.25, abs=1e-4)
                assert played[swings & wand].sum() / played[swings].sum() == pytest.approx(0.1, abs=1e-4)
    assert np.allclose(np.divide(weight[(0, 2)], weight[(0,)]), 0.625, atol=1e-3)


def test_the_repair_of_a_widened_network_leaves_the_new_inputs_at_zero(parent):
    """The wand's columns start at 0, not at random: nothing for the warm start's repair to report."""
    wide, _ = recipe.widen_loaded(parent, 'hitnet', {'tokens': [*GROUPS, 'wand']})
    found = untrained(wide, [Run('gone', {})])
    assert not set(found.columns) & set(_native.WAND_OBS_SPEC)
    obs = _obs()
    assert torch.equal(repair(wide, found, Seen()).get_value(obs), wide.get_value(obs))


def test_any_percent_networks_and_checkpoints_say_nothing_of_the_wand(parent, tmp_path):
    """No key, no setting, no weight, and the schema numbers every checkpoint had; the wand's has numbers of its own."""
    config = parent.config.to_dict()
    assert 'wand_share' not in config and not set(config['obs_spec']) & set(_native.WAND_OBS_SPEC)
    assert set(config['obs_spec']) == set(_native.OBS_SPEC)
    assert not any('wand' in name or 'swing' in name for name in parent.state_dict())
    with pytest.raises(ValueError, match="only the token group 'wand' has"):
        recipe.create_network('hitnet', {**SMALL, 'tokens': GROUPS, 'wand_share': 0.1})
    saved = registry.load_checkpoint(registry.save_checkpoint('x', 'any', parent, root=tmp_path))
    assert (saved['action_schema_version'], saved['obs_schema_version']) == (5, 14)
    wide, _ = recipe.widen_loaded(parent, 'hitnet', {'tokens': [*GROUPS, 'wand']})
    path = registry.save_checkpoint('x', 'hundred', wide, root=tmp_path)
    again, checkpoint = registry.load_model(path)
    assert (checkpoint['action_schema_version'], checkpoint['obs_schema_version']) == (6, 15)
    obs = _obs()
    with torch.no_grad():
        assert torch.equal(again.eval().heads(obs)[0].flat(), wide.eval().heads(obs)[0].flat())
    # The numbers and the keys go together.
    for wrong in ({**checkpoint, 'action_schema_version': 5}, {**checkpoint, 'obs_schema_version': 14},
                  {**saved, 'action_schema_version': 6}, {**saved, 'obs_schema_version': 15}):
        assert 'a network with the wand has action schema 6' in registry.schema_problem(wrong)


def test_neither_network_plays_the_other_s_tasks(parent, tmp_path):
    """Both ways, at a chain's, an evaluation's and a training's gate."""
    wide, _ = recipe.widen_loaded(parent, 'hitnet', {'tokens': [*GROUPS, 'wand']})
    any_percent, hundred = (registry.load_checkpoint(registry.save_checkpoint('x', name, network, root=tmp_path))
                            for name, network in (('any', parent), ('hundred', wide)))
    registry.check_forms(any_percent, 'x', [_Task(False)])
    registry.check_forms(hundred, 'x', [_Task(True)])
    with pytest.raises(registry.SchemaMismatchError, match='knows nothing of the magic wand, and darknut offers it'):
        registry.check_forms(any_percent, 'x', [_Task(True)])
    with pytest.raises(registry.SchemaMismatchError, match="plays with the magic wand, and darknut doesn't offer it"):
        registry.check_forms(hundred, 'x', [_Task(False)])
    recipe.check_network_reads(parent, [_Family(False)])
    recipe.check_network_reads(wide, [_Family(True)])
    with pytest.raises(Refused, match='the tasks offer the magic wand'):
        recipe.check_network_reads(parent, [_Family(True)])
    with pytest.raises(Refused, match="plays with the magic wand and the tasks don't offer it"):
        recipe.check_network_reads(wide, [_Family(False)])
    with pytest.raises(Refused, match='the wand'):
        recipe.check_obs_agree([_Family(True, 'darknut'), _Family(False, 'goriya')])


def test_an_any_percent_teacher_labels_no_row_with_the_rod_in_hand(parent, tmp_path):
    """Shared by the two routes it may label the doors before the rod; from there on its odds would teach the student
    never to use the wand, through weights behind the rod that nothing ever trained: refused, the wand legal on the row
    or not; and it never acts in such a task."""
    path = registry.save_checkpoint('darknut', 'any', parent, root=tmp_path)
    make = lambda wand: collect.Teachers(['darknut'], 'cpu', tmp_path, checkpoints={'darknut': str(path)},
                                         configs={'darknut': _Task(wand)})
    shared, obs, rod = make(True), _obs(), _native.LINK_FEATURES.index('rod')
    obs['link'][:, rod] = 0
    before, _ = shared.label('darknut', obs, _mask((0, 1)))
    assert torch.equal(before, make(False).label('darknut', obs, _mask((0, 1)))[0])
    obs['link'][ROWS - 1, rod] = 1
    with pytest.raises(ValueError, match='darknut: a row where Link holds the magic rod'):
        shared.label('darknut', obs, _mask((0, 1)))
    with pytest.raises(registry.SchemaMismatchError, match="can't play a task with items"):
        shared.native('darknut')


def test_demonstrations_with_the_wand_are_a_file_of_their_own(parent, tmp_path):
    """Written under action schema 6 and read back; an any% network can't clone them; any%'s files keep schema 5."""
    def rows(wand):
        return [{k: v[i].numpy() for k, v in _obs(wand).items()} for i in range(3)]
    paths = {wand: tmp_path / f'{wand}.npz' for wand in (True, False)}
    for wand, path in paths.items():
        demos.save_demos(path, rows(wand), [(SWINGS[0], 0, 2 if wand else 1)] * 3)
        with np.load(path) as data:
            assert int(data['action_schema']) == (6 if wand else 5) and (f'obs/{WAND_KEY}' in data.files) == wand
        assert demos.load_demos([path])[2].tolist() == [[SWINGS[0], 0, 2 if wand else 1]] * 3
    recipe.check_demos(parent, [_Family(False)], [paths[False]])
    with pytest.raises(Refused, match='recorded in a 100% task that offers the magic wand'):
        recipe.check_demos(parent, [_Family(False)], [paths[True]])
    wide, _ = recipe.widen_loaded(parent, 'hitnet', {'tokens': [*GROUPS, 'wand']})
    recipe.check_demos(wide, [_Family(True)], [paths[True]])
    with pytest.raises(Refused, match='no entity_wand, wand'):
        recipe.check_demos(wide, [_Family(True)], [paths[False]])


def test_only_a_hitnet_with_the_wand_s_group_reads_it():
    """The layout follows the token group; no other architecture gets the keys."""
    assert WAND_KEY not in nets.create('wide', recipe.layout({}), hidden_dim=32, depth=1).config.obs_spec
    assert set(recipe.layout({'tokens': ['wand']})) - set(recipe.layout({})) == set(_native.WAND_OBS_SPEC)

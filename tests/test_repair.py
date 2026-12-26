"""``triforce.repair``: a network trained on rows that never light some inputs is found out by its own weights and its
optimizer's record, and repaired it plays as it did, the untrained inputs saying nothing until they are trained."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from triforce import nets, registry, repair
from triforce.lab import train
from triforce.actions import MASK_SIZE
from triforce.model import obs_spec_from_space
from triforce.nets.hitnet import widen_tokens
from triforce.observation import LINK_FEATURES, observation_space
from triforce.repair import Run, Seen, untrained

ROWS = 48
ROOMS = (5, 9, 11)                                      # the rooms the training shows
NEW_ROOM = 40                                           # one it doesn't
DARK = [LINK_FEATURES.index(n) for n in ('rod', 'book')]
SETTINGS = {'tokens': ['type', 'features', 'rel'], 'feed': True, 'hidden_dim': 640, 'hit_dim': 32, 'depth': 2,
            'hit_depth': 1, 'layers': 1}


def _obs(seed: int, rooms=ROOMS, dark: bool = False) -> dict:
    """Rows with every input lit but ``DARK``, which ``dark`` lights, in ``rooms``."""
    draw = torch.Generator().manual_seed(seed)
    obs = {}
    for key, entry in obs_spec_from_space(observation_space()).items():
        shape = (ROWS, *entry['shape'])
        if entry['vocab'] is not None:
            obs[key] = torch.randint(1, min(entry['vocab'], 30), shape, generator=draw)
        else:
            obs[key] = torch.rand(shape, generator=draw) + 0.1
    obs['room_id'] = torch.tensor(rooms)[torch.randint(0, len(rooms), (ROWS, 1), generator=draw)]
    obs['link'][:, DARK] = float(dark)
    obs['action_mask'] = torch.ones(ROWS, MASK_SIZE, dtype=torch.bool)
    return obs


def _heads(network, obs) -> torch.Tensor:
    with torch.no_grad():
        heads, _ = network.eval().heads(obs)
    return torch.cat([heads.flat(), heads.value[:, None], heads.aux['hit']], dim=1)


@pytest.fixture(scope='module', name='trained')
def _trained():
    """(network, its checkpoint) after a few Adam steps on rows that leave ``DARK`` unlit and ``NEW_ROOM`` unentered."""
    torch.manual_seed(1)
    network = nets.create('hitnet', obs_spec_from_space(observation_space()), **SETTINGS)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3, eps=1e-5)
    for step in range(3):
        heads, _ = network.train().heads(_obs(step))
        loss = heads.flat().pow(2).mean() + heads.value.pow(2).mean() + (heads.aux['hit'] - 1).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return network, {'optimizer': optimizer.state_dict(), 'model_config': network.config.to_dict(),
                     'state_dict': {name: weight.clone() for name, weight in network.state_dict().items()}}


def test_what_no_row_lit_is_found_without_a_list(trained):
    """The unlit columns and no other, the untouched codes: by the optimizer's record."""
    network, checkpoint = trained
    found = untrained(network, [Run('run', checkpoint)])
    assert found.columns == {'link': DARK} and not found.unknown
    assert sorted(set(range(60)) - set(found.codes['room_id'])) == sorted(ROOMS)
    assert found.codes['entity_types'] == [0, *range(30, network.type_embedding.num_embeddings)]


def test_repaired_it_plays_as_before_and_the_untrained_inputs_say_nothing(trained):
    """On rows without them, bit for bit the same; lit, they change nothing (they changed much); a new room reads as
    the average of its family's rooms."""
    network, checkpoint = trained
    found = untrained(network, [Run('run', checkpoint)])
    before = {k: v.clone() for k, v in network.state_dict().items()}
    fixed = repair.repair(network, found, Seen(rooms={'goriya': {5, 9, NEW_ROOM}, 'zol': {11}}))
    assert all(torch.equal(v, before[k]) for k, v in network.state_dict().items()), "the given network is left alone"
    known, lit = _obs(7), _obs(7, dark=True)
    assert torch.equal(_heads(fixed, known), _heads(network, known))
    assert not torch.allclose(_heads(network, lit), _heads(network, known), atol=1e-3)
    assert torch.equal(_heads(fixed, lit), _heads(fixed, known))
    codes = fixed.room_embedding.weight
    assert torch.allclose(codes[NEW_ROOM], codes[[5, 9]].mean(0))
    assert torch.allclose(codes[41], codes[sorted(ROOMS)].mean(0)), "a room no task plays: every trained room's"
    assert torch.equal(codes[sorted(ROOMS)], network.room_embedding.weight[sorted(ROOMS)])


def test_a_repaired_input_learns_at_the_first_update(trained):
    """Set to 0, not frozen: one update on rows that light it moves it in every layer that reads it."""
    network, checkpoint = trained
    fixed = repair.repair(network, untrained(network, [Run('run', checkpoint)]), Seen())
    optimizer = torch.optim.Adam(fixed.parameters(), lr=1e-3, eps=1e-5)
    heads, _ = fixed.train().heads(_obs(3, dark=True))
    (heads.flat().pow(2).mean() + heads.value.pow(2).mean() + (heads.aux['hit'] - 1).pow(2).mean()).backward()
    optimizer.step()
    weights = dict(fixed.named_parameters())
    layers = [(name, start) for name, key, start, _ in fixed.raw_inputs() if key == 'link']
    assert {name for name, _ in layers} == {'link_proj.weight', 'policy_tower.0.weight', 'value_tower.0.weight',
                                            'hit_tower.0.weight'}
    for name, start in layers:
        assert (weights[name][:, [start + i for i in DARK]] != 0).any(0).all(), name


def test_a_distilled_student_is_judged_by_the_rows_it_learned_from(trained, tmp_path):
    """The first of a line, saved without its optimizer: its checkpoint names its rows, and a code any of them holds is
    trained, though no start state shows it (an item dropped in a fight, a cave entered on the way).  Its rows gone, no
    code is judged, none is changed, those that may be untrained are named, and so is the folder that is missing."""
    network, checkpoint = trained
    rows = tmp_path / 'cache'
    rows.mkdir()
    np.save(rows / 'obs_room_id.npy', np.array([[5], [77]], np.int16))
    np.save(rows / 'obs_entity_types.npy', np.array([[0, 3, 50]], np.uint8))
    student = {**checkpoint, 'optimizer': None, 'distill': {'cache': str(rows)}}
    found = untrained(network, [Run('student', student)])
    assert found.columns == {'link': DARK}, "by their length"
    assert not {5, 77} & set(found.codes['room_id']) and NEW_ROOM in found.codes['room_id']
    assert not {0, 50} & set(found.codes['entity_types']) and 51 in found.codes['entity_types']
    assert str(rows) in repair.witnesses([Run('student', student)])[0].read
    student['distill'] = {'cache': str(tmp_path / 'no')}
    lost = untrained(network, [Run('student', student)])
    assert lost.columns == {'link': DARK} and not lost.codes and NEW_ROOM in lost.unknown['room_id']
    assert f"are gone ({tmp_path / 'no'})" in repair.witnesses([Run('student', student)])[0].read
    kept = repair.repair(network, lost, Seen())
    assert torch.equal(kept.room_embedding.weight, network.room_embedding.weight)
    # It was itself started from another (``distill.init``): weight by weight against it, its own rows aren't needed.
    later = copy.deepcopy(student)
    later['state_dict']['room_embedding.weight'][NEW_ROOM] += 1
    found = untrained(network, [Run('later', later), Run('first', checkpoint)])
    assert NEW_ROOM not in found.codes['room_id'] and 41 in found.codes['room_id']


def test_a_record_that_faded_hides_nothing_that_was_trained(trained):
    """``exp_avg_sq`` fades to 0 where an input stopped coming long ago.  A code that differs from the parent's was
    trained whatever the record says; and the record of a long first run is not believed: nothing is judged by it."""
    network, checkpoint = trained
    names = [n for n, _ in network.named_parameters()]
    first = copy.deepcopy(checkpoint)
    first['state_dict']['room_embedding.weight'][5] -= 1            # the later run moved it
    for state in (checkpoint, first):
        assert (state['optimizer']['state'][names.index('room_embedding.weight')]['exp_avg_sq'][5] != 0).any()
    faded = copy.deepcopy(checkpoint)
    for state in (faded, first):
        state['optimizer']['state'][names.index('room_embedding.weight')]['exp_avg_sq'][5] = 0
    found = untrained(network, [Run('later', faded), Run('first', first)])
    assert 5 not in found.codes['room_id'] and NEW_ROOM in found.codes['room_id']
    for entry in faded['optimizer']['state'].values():
        entry['step'] = torch.tensor(200_000.0)
    found = untrained(network, [Run('long', faded)])
    assert not found.codes and {5, NEW_ROOM} <= set(found.unknown['room_id']) and 9 not in found.unknown['room_id']
    assert found.columns == {'link': DARK}, "their length still tells"


def test_a_column_the_record_or_the_parent_says_was_trained_is_trained_whatever_its_length(trained):
    network, checkpoint = trained
    names = [n for n, _ in network.named_parameters()]
    state = copy.deepcopy(checkpoint)
    state['optimizer']['state'][names.index('link_proj.weight')]['exp_avg_sq'][:, DARK[0]] = 1.0
    assert untrained(network, [Run('a', state)]).columns == {'link': DARK[1:]}
    assert untrained(network, [Run('a', checkpoint), Run('b', state)]).columns == {'link': DARK[1:]}, "an ancestor's too"
    turned = copy.deepcopy(checkpoint)
    turned['state_dict']['link_proj.weight'][:, DARK[0]] *= -1      # as long as it was
    assert untrained(network, [Run('a', checkpoint), Run('b', turned)]).columns == {'link': DARK[1:]}


def test_what_was_neutralised_once_is_never_judged_again(trained):
    """A run that began repaired holds zeros and averages where its parent holds the random draw, and may have trained
    them since: neither its record, nor its parent, nor a length says anything of them any more."""
    network, checkpoint = trained
    found = untrained(network, [Run('any', checkpoint)])
    fixed = repair.repair(network, found, Seen())
    own = {'columns': found.columns, 'codes': found.codes}
    after = {**checkpoint, 'state_dict': {k: v.clone() for k, v in fixed.state_dict().items()}}
    history = [Run('hundred', after, own), Run('any', checkpoint)]
    assert repair.witnesses(history)[0].trained == {**{k: set() for k in repair.witnesses(history)[0].trained},
                                                    **repair.witnesses(history)[1].trained}, "the repair is no training"
    again = untrained(fixed, history)
    assert not again.columns and not any(again.codes.values()) and not again.unknown
    # As this module's own file, which trained nothing.
    again = untrained(fixed, [Run('file', {**after, 'optimizer': None, 'repair': {'repaired': own}}, own), history[1]])
    assert not again.columns and not any(again.codes.values())


def test_an_ancestor_that_read_fewer_inputs_and_one_that_is_gone(trained, tmp_path):
    """Widened since: the added columns, still 0, are nothing to repair.  An ancestor whose checkpoint is gone ends the
    line, saying so: the columns are still judged by their length, the codes are not."""
    network, checkpoint = trained
    wide = widen_tokens(network, [*SETTINGS['tokens'], 'chase', 'shooter'], network.config.obs_spec)
    later = {'model_config': wide.config.to_dict(), 'state_dict': wide.state_dict()}
    found = untrained(wide, [Run('wide', later), Run('first', checkpoint)])
    assert found.columns == {'link': DARK} and NEW_ROOM in found.codes['room_id']
    path = registry.save_checkpoint('x', 'child', network, root=tmp_path, extra={'lab': {'source': str(tmp_path / 'gone')}})
    history = repair.checkpoints(path)
    assert [run.name for run in history] == [str(path), str(tmp_path / 'gone')] and not history[1].checkpoint
    assert "can't be read" in repair.witnesses(history)[1].read
    found = untrained(network, history)
    assert found.columns == {'link': DARK} and not found.codes and NEW_ROOM in found.unknown['room_id']
    # One this code can't build is as good as gone.
    odd = {**checkpoint, 'model_config': {**checkpoint['model_config'], 'arch': 'nope'}}
    assert not untrained(network, [Run('a', checkpoint), Run('odd', odd)]).codes


def test_a_layer_wider_than_tall_can_t_tell_and_says_so():
    """Without a record no layer of a small network judges ``history``: named as unknown, not repaired."""
    network = nets.create('hitnet', obs_spec_from_space(observation_space()), **{**SETTINGS, 'hidden_dim': 64})
    found = untrained(network, [Run('a', {'model_config': network.config.to_dict(), 'state_dict': network.state_dict()})])
    assert 'history' in found.unknown and 'history' not in found.columns
    assert found.columns['link'] == list(range(len(LINK_FEATURES))), "Link's own layer is tall enough"


class _Task:
    """A task as the loader's checks read it."""
    name = 'zol'

    def __init__(self, wand: bool):
        self._items = {'wand': True} if wand else {}

    def to_dict(self):
        return {'items': self._items}


def _load(path, *flags, wand: bool = False):
    args = train.parse_args(['--name', 'x', '--families', 'zol', '--arch', 'hitnet', '--arch-config', json.dumps(SETTINGS),
                             '--load', str(path), *flags])
    return train.initial_network(args, None, [SimpleNamespace(key='zol', config=_Task(wand))])


def test_only_a_run_with_the_wand_or_one_that_asks_starts_repaired(trained, tmp_path, monkeypatch, capsys):
    """``--load``: an any% run starts from the loaded weights bit for bit, says in one line what its tasks show that was
    never trained, and draws from torch's generator what a plain load does; a 100% run, or ``--repair-untrained``,
    starts repaired and records what it changed."""
    network, checkpoint = trained
    monkeypatch.setattr(repair, 'look', lambda *args: Seen({'link': set(DARK)}, {'room_id': {5, NEW_ROOM}},
                                                           {'zol': {5, NEW_ROOM}}))
    path = registry.save_checkpoint('x', 'run', network, root=tmp_path)
    torch.save({**registry.load_checkpoint(path), **checkpoint}, path)
    loaded = registry.load_model(path)[0].state_dict()
    capsys.readouterr()
    before = torch.random.get_rng_state()
    plain, _, _, report = _load(path)
    assert all(torch.equal(v, loaded[k]) for k, v in plain.state_dict().items())
    assert report['applied'] is False and 'repaired' not in report
    said = [line for line in capsys.readouterr().out.splitlines() if 'never trained' in line]
    assert len(said) == 1 and 'rod, book' in said[0] and '0:0x28' in said[0] and 'left as they are' in said[0]
    drew = torch.random.get_rng_state()
    torch.random.set_rng_state(before)
    registry.load_model(path)
    assert torch.equal(torch.random.get_rng_state(), drew), "the look for them drew nothing"
    for changed, _, _, report in (_load(path, wand=True), _load(path, '--repair-untrained')):
        assert report['applied'] and report['repaired']['columns'] == {'link': DARK}
        assert not changed.link_proj.weight[:, DARK].any() and not torch.equal(changed.room_embedding.weight[NEW_ROOM],
                                                                               loaded['room_embedding.weight'][NEW_ROOM])
        assert torch.equal(changed.room_embedding.weight[NEW_ROOM], changed.room_embedding.weight[5]), "its family's"


def test_a_history_that_can_t_be_read_stops_a_run_with_the_wand_alone(trained, tmp_path, monkeypatch, capsys):
    """What its tasks show may be random weights, and nothing says so any more: refused, naming what is missing, unless
    accepted.  An any% run goes on, whatever is wrong with the history or the look at it."""
    network, _ = trained
    monkeypatch.setattr(repair, 'look', lambda *args: Seen({}, {'room_id': {NEW_ROOM}}, {}))
    path = registry.save_checkpoint('x', 'student', network, root=tmp_path,
                                    extra={'distill': {'cache': str(tmp_path / 'gone')}})
    with pytest.raises(SystemExit, match=r'0:0x28(.|\n)*are gone(.|\n)*accept-unjudged'):
        _load(path, wand=True)
    accepted, _, _, report = _load(path, '--accept-unjudged', wand=True)
    assert report['applied'] and torch.equal(accepted.room_embedding.weight, network.room_embedding.weight)
    assert _load(path)[3]['met']['unknown'] == {'room_id': ['0:0x28']}

    def broken(*_args):
        raise OSError("no such states")
    monkeypatch.setattr(repair, 'look', broken)
    plain, _, _, report = _load(path)
    assert report == {'applied': False, 'error': 'OSError: no such states'} and 'nothing is changed' in capsys.readouterr().out
    assert torch.equal(plain.link_proj.weight, network.link_proj.weight)
    with pytest.raises(OSError):
        _load(path, wand=True)


def test_a_room_s_code_is_the_observation_s():
    """A dungeon's cellar shares its room's code; an overworld cave has its own."""
    assert [repair.room_name(repair.room_code(*room)) for room in
            [(4, 0x20, False), (6, 0x75, True), (0, 0x2F, True), (0, 0x2F, False)]] == [
        '4:0x20', '6:0x75', '0:0x2f cave', '0:0x2f']

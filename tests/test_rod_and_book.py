"""The magic rod and the book reach the 100% network from the first decision Link holds them (the owner, Dec 25: they must
be "inputs into the network" and trained): played through the two cellars that hold them (6:0x75, 8:0x6f) from the route's
own states, in a training start, in a chain by a served network, and in the chain's replay played again as a
demonstration.  The truth is the game's memory at every decision, never the observation itself.  Then the lab's whole
way from an any% network to a 100% one at the door after the rod."""

import json

import numpy as np
import pytest
import torch

from triforce import _native, inputs, nets, registry, repair
from triforce.actions import (DIRECTION_INDEX, DURATIONS, FORM_KINDS, NUM_DIRECTIONS, NUM_DURATIONS, NUM_KINDS,
                              ActionMask)
from triforce.evaluate import evaluate_specialist
from triforce.lab import collect, train
from triforce.lab.recipe import layout
from triforce.model import MASK_KEY, WAND_KEY
from triforce.ppo import PPO
from triforce.runner import Policies
from triforce.nets.base import Heads, NetConfig
from triforce.nets.serve import Server
from triforce.observation import LINK_FEATURES, WAND_FEATURES
from triforce.replay import meta, record_options
from triforce.specialist import load_specialist
from triforce.visit_index import START_LEAD, GamePlayer, demo_env
from triforce.zelda_enums import ActionKind, Direction

from .conftest import REPO_STATES_DIR, ROOT, require_rom, require_state

ROUTE = 'hundred'
ROD, BOOK = 0x65F, 0x661                                # asm:InvRod, asm:InvBook
X, Y = LINK_FEATURES.index('x'), LINK_FEATURES.index('y')
# (the cellar's door, the item's address, its column, the room above, the family that plays it, its door after)
CELLARS = [('hundred_6_75cave_0', ROD, 'rod', (6, 0x09), 'wizzrobe', 'hundred_6_09c_0'),
           ('hundred_8_6fcave_0', BOOK, 'book', (8, 0x7C), 'darknut', 'hundred_8_7cc_0')]


def way(x: int, y: int, held: bool) -> Direction:
    """An item cellar by its ladders: down the left one, along the floor, up the right one, over to the item; and back."""
    if not held and x < 64 and y < 189:
        return Direction.S
    if not held and y <= 141:
        return Direction.W
    if held and (y >= 189 or x < 64):                   # to the left ladder, and up it
        return Direction.W if x > 51 else Direction.E if x < 45 else Direction.N
    if not 173 <= x <= 179:
        return Direction.E if x < 176 else Direction.W
    return Direction.S if held else Direction.N


def length(x: int, direction: Direction) -> int:
    """The frames of a step: 4 across near a ladder, else 8."""
    return 4 if direction in (Direction.E, Direction.W) and min(abs(x - 176), abs(x - 48)) < 16 else 8


class Walker(torch.nn.Module):
    """A served network that walks the cellar (``way``, by the ``item`` column it is given), swings where a step is
    barred (a Keese) and waits elsewhere."""

    def __init__(self, item: str, room: int):
        super().__init__()
        self.item, self.room = LINK_FEATURES.index(item), room
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = NetConfig({'arch': 'walker', 'obs_spec': layout({'tokens': ['wand']})})

    def heads(self, obs, state=None):
        rows = obs['link'].shape[0]
        kind = torch.zeros(rows, NUM_KINDS)
        direction = torch.zeros(rows, NUM_KINDS, NUM_DIRECTIONS)
        duration = torch.zeros(rows, NUM_KINDS, NUM_DURATIONS)
        for i in range(rows):
            link, mask = obs['link'][i].cpu(), obs[MASK_KEY][i].cpu()
            x, y = round(float(link[X]) * 255), round(float(link[Y]) * 176 + 64)
            go = way(x, y, bool(link[self.item] > 0))
            legal = {k: bool(mask[NUM_KINDS + int(k) * NUM_DIRECTIONS + DIRECTION_INDEX[go]]) for k in ActionKind}
            here = int(obs['room_id'][i]) == self.room
            kind[i, ActionKind.WAIT], kind[i, ActionKind.MOVE] = 60 if here else 200, 100 if legal[ActionKind.MOVE] else 50
            for swing in FORM_KINDS:
                kind[i, swing] = 80 if legal[swing] else 0
            direction[i, :, DIRECTION_INDEX[go]] = 100
            duration[i, ActionKind.MOVE, DURATIONS.index(length(x, go))] = 100
        return Heads(kind, direction, duration, torch.zeros(rows)), state


def _task(family: str):
    return load_specialist(str(ROOT / 'specialists' / ROUTE / f'{family}.yaml'))


def _held(ram, address: int) -> bool:
    return bytes(ram)[address] != 0


@pytest.mark.parametrize('door, address, item, above, family, after', CELLARS)
def test_from_a_training_start_the_item_s_column_turns_on_with_the_item(door, address, item, above, family, after):
    """A reset at the cellar's door, played to the item and out: at every decision the column says what the game's memory
    does; and the training starts past the pickup hold it at their first observation, the wand's keys with it."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments, unused-argument
    require_state(door), require_state(after)
    column = LINK_FEATURES.index(item)
    env = _native.Env(_task('equipment-room').replace(harvested_fraction=0.0), states_dir=str(REPO_STATES_DIR), seed=0)
    obs, _ = env.reset(options={'start_state': door})
    told = []
    for _ in range(150):
        ram = bytes(env.state.ram)
        told.append((_held(ram, address), bool(obs['link'][column] > 0)))
        go = way(ram[0x70], ram[0x84], told[-1][0])
        for text in (f'MOVE {go.name} {length(ram[0x70], go)}', f'SWORD {go.name}', f'BEAMS {go.name}', 'WAIT 4',
                     'MOVE S 4', 'MOVE E 4', 'MOVE N 4', 'MOVE W 4'):
            try:
                obs, _, terminated, truncated, info = env.step(text)
                break
            except _native.InvalidActionError:
                continue
        if terminated or truncated:
            break
    assert info.get('outcome') == 'success', (info.get('ending'), ram[0x70], ram[0x84])
    assert all(truth == seen for truth, seen in told) and {truth for truth, _ in told} == {False, True}
    later = _native.Env(_task(family).replace(harvested_fraction=0.0), states_dir=str(REPO_STATES_DIR), seed=0)
    obs, _ = later.reset(options={'start_state': after})
    assert obs['link'][column] == 1 and _held(later.state.ram, address)
    # The wand's own keys follow the rod: usable wherever the mask offers a swing with it.
    mask = ActionMask.from_flat(obs[MASK_KEY])
    assert obs[WAND_KEY][WAND_FEATURES.index('wand_usable')] or not any('WAND' in mask.forms(k) for k in FORM_KINDS)
    assert set(obs) >= set(_native.WAND_OBS_SPEC)


@pytest.mark.parametrize('door, address, item, above, family, after', CELLARS)
def test_in_a_chain_and_in_its_replay_the_item_s_column_turns_on_with_the_item(door, address, item, above, family, after,
                                                                              tmp_path):
    """A chain from the same door, a served network walking: every decision's column against the memory of the chain's
    recording, in the cellar and in the room above it.  Then the room above from the recording, its decisions played
    again as demonstrations are made (``visit_index.demo_env``): the same memory, `link` and wand's keys, bit for bit."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals, unused-argument
    require_rom()
    require_state(door)
    families = ['equipment-room', family]
    cellar = _native.ChainTask([_task(name) for name in families], ROUTE, [0], start_from=door, max_steps=120,
                               states_dir=str(REPO_STATES_DIR), policies=families)
    server = Server(device='cpu', wand=True)
    try:
        with _native.EnvPool(cellar, num_envs=1, threads=1, seed=0,
                             record=record_options(meta('chain', [], route=ROUTE))) as pool:
            assert pool.wand
            start = demo_env('equipment-room', ROUTE, _native.ZCORE_TIMING)
            room = int(start.reset(seed=0, options={'start_state': str(REPO_STATES_DIR / f'{door}.state')})[0]['room_id'][0])
            other = Server(device='cpu').policy(Walker(item, room))
            with pytest.raises(ValueError, match="the pool's observations have the wand's keys"):
                pool.play([other, other], act='argmax')
            policy = server.policy(Walker(item, room))
            pool.play([policy, policy], act='argmax', record='observations')
            assert pool.wait_idle(timeout=120)
            events, (play,) = pool.poll_events(), pool.poll_plays()
    finally:
        server.close()
    data = next(e['data'] for e in events if e['type'] == 'replay')
    rooms = [(e['level'], e['room']) for e in events if e['type'] == 'room']
    assert rooms[0] == (above[0], int(door[len('hundred_x_'):][:2], 16)) and rooms[-1] == above, rooms
    decisions, game = _native.Replay(data).decisions(), GamePlayer(data)
    column, link = LINK_FEATURES.index(item), play['obs']['link']
    truth = [_held(game.ram_at(int(frame)), address) for frame in decisions['frame']]
    assert len(truth) == len(link) and np.array_equal(link[:, column] > 0, truth)
    in_cellar = play['policy'] == 0
    assert {truth[i] for i in np.flatnonzero(in_cellar)} == {False, True} and all(np.asarray(truth)[~in_cellar])
    assert (~in_cellar).sum() > 3, "decisions in the room above"

    # The room above again, from the replay's own machine: the same memory at every decision, the same columns. (The
    # cellar can't be: the draw a chain makes at its start is written after the replay's first state.)
    game = GamePlayer(data)
    rows = np.flatnonzero(~in_cellar)
    state = tmp_path / f"{after.rsplit('_', 1)[0]}_h0_0.state"
    state.write_bytes(game.state_at(int(decisions['frame'][rows[0]]) - START_LEAD))
    env = demo_env(family, ROUTE, _native.ZCORE_TIMING)
    obs, _ = env.reset(seed=0, options={'start_state': str(state)})
    compared = 0
    for row in rows:
        assert bytes(env.state.ram) == game.ram_at(int(decisions['frame'][row])), int(row)
        for key in ('link', *_native.WAND_OBS_SPEC):
            assert np.array_equal(np.asarray(obs[key]), play['obs'][key][row]), (int(row), key)
        compared += 1
        obs, _, terminated, truncated, _ = env.step(tuple(int(i) for i in play['actions'][row]))
        if terminated or truncated:
            break
    assert compared > 3


def test_a_100_percent_network_reads_what_the_cellars_give():
    """The network a training makes for these tasks (their token groups and the wand's) reads the rod, the book and the
    wand's keys: at the door after the rod, each one changed alone changes what it computes."""
    require_state('hundred_6_09c_0')
    env = _native.Env(_task('wizzrobe').replace(harvested_fraction=0.0), states_dir=str(REPO_STATES_DIR), seed=0)
    obs, _ = env.reset(options={'start_state': 'hundred_6_09c_0'})
    groups = ['type', 'features', 'rel', 'threat', 'chase', 'shooter', 'wizzrobe', 'wand']
    torch.manual_seed(0)
    network = nets.create('hitnet', layout({'tokens': groups}), tokens=groups, feed=True).eval()
    assert set(network.config.obs_spec) == set(obs)
    batch = {key: torch.as_tensor(np.asarray(value))[None] for key, value in obs.items()}
    with torch.no_grad():
        before = network.heads(batch)[0].flat()
        for key, column in [('link', LINK_FEATURES.index('rod')), ('link', LINK_FEATURES.index('book')),
                            ('wand', WAND_FEATURES.index('wand_usable')), ('wand', WAND_FEATURES.index('shot_live'))]:
            other = {**batch, key: batch[key].clone()}
            other[key][0, column] = 1 - other[key][0, column]
            assert not torch.allclose(network.heads(other)[0].flat(), before, atol=1e-6), (key, column)


def test_a_chain_slot_of_a_100_percent_network_plays_by_the_100_percent_task():
    """Whatever other blocks it reads: one without `threat` and `chase` reads no switched block, and still gets the
    route task's items; an any% network in the same slot gets its family's own task, without the wand."""
    require_state('hundred_6_09c_0')
    small = {'d_model': 32, 'layers': 1, 'link_out': 32, 'hidden_dim': 32, 'depth': 1, 'hit_dim': 32, 'hit_depth': 1}
    for groups in (['type', 'features', 'wand'], ['type', 'features']):
        network = nets.create('hitnet', layout({'tokens': groups}), tokens=groups, **small)
        policies = Policies(networks={'darknut': network}, names=['darknut'], route=ROUTE)
        assert [registry.wand_on(config) for config in policies.configs] == ['wand' in groups] * len(policies.names)


def test_a_tasks_rooms_are_the_observations():
    """The rooms a family's average is taken over are named by the ids the network reads, cellars too."""
    for family, door in (('equipment-room', 'hundred_6_75cave_0'), ('wizzrobe', 'hundred_6_09c_0')):
        require_state(door)
        task = _task(family)
        env = _native.Env(task.replace(harvested_fraction=0.0), states_dir=str(REPO_STATES_DIR), seed=0)
        seen = int(env.reset(options={'start_state': door})[0]['room_id'][0])
        assert seen in {repair.room_code(*room) for room in task.rooms}, (family, repair.room_name(seen))


def test_the_pool_refuses_a_network_that_doesn_t_know_its_task_s_swings():
    """Slot by slot, whoever serves it: an any% network on a task with the wand, a 100% one on a task without."""
    require_state('hundred_6_19n_0')
    small = {'d_model': 32, 'layers': 1, 'link_out': 32, 'hidden_dim': 32, 'depth': 1, 'hit_dim': 32, 'hit_depth': 1}
    tasks = {True: _task('like-like'), False: load_specialist(str(ROOT / 'specialists' / 'd3first' / 'like-like.yaml'))}
    for offered, task in tasks.items():
        door = 'hundred_6_19n_0' if offered else 'd3first_4_32w_0'
        job = _native.EvalTask(task, [(door, 0)], states_dir=str(REPO_STATES_DIR))
        server = Server(device='cpu', wand=offered)
        try:
            with _native.EnvPool(job, num_envs=1, threads=1, seed=0) as pool:
                groups = ['type', 'features'] if offered else ['type', 'features', 'wand']
                network = nets.create('hitnet', layout({'tokens': groups}), tokens=groups, **small)
                with pytest.raises(ValueError, match=f"knows the wand: {str(not offered).lower()}"):
                    pool.play([server.policy(network)], act='argmax')
        finally:
            server.close()


def test_an_any_percent_network_goes_on_as_a_100_percent_one_end_to_end(tmp_path, monkeypatch, capsys):
    """The lab, from an any% run to a 100% one at the door after the rod (6:0x19, Like-Likes): loaded, widened with the
    wand's group, repaired, trained an update, saved under the wand's schemas; then it plays the door, its recording
    names the four forms, and the any% task refuses it as its own refuses the any% network."""
    require_state('hundred_6_19n_0')
    for module in (inputs, collect):
        monkeypatch.setattr(module, 'check_route_tables', lambda *args, **kwargs: None)     # no 100% game exists yet
    small = {'d_model': 32, 'layers': 1, 'link_out': 32, 'hidden_dim': 32, 'depth': 1, 'hit_dim': 32, 'hit_depth': 1,
             'feed': True}
    groups = ['type', 'features', 'rel', 'threat', 'chase', 'shooter', 'wizzrobe']
    task = _task('like-like').replace(start_states=['6_19n*_[0-9]'], harvested_fraction=0.0, max_steps=40).to_dict()
    any_percent = load_specialist(str(ROOT / 'specialists' / 'd3first' / 'like-like.yaml')).replace(
        start_states=['4_32*_[0-9]'], harvested_fraction=0.0, max_steps=40).to_dict()
    files = {}
    for name, config in (('hundred', task), ('any', any_percent)):
        config['curriculum'] = {**(config.get('curriculum') or {}), 'enabled': False}
        files[name] = tmp_path / f'{name}.yaml'
        files[name].write_text(json.dumps(config), encoding='utf-8')
    common = ['--parallel', '2', '--steps-per-update', '64', '--iterations', '1', '--device', 'cpu', '--seed', '5',
              '--models-dir', str(tmp_path / 'models'), '--states-dir', str(REPO_STATES_DIR), '--arch', 'hitnet',
              '--no-task-demos']
    first = train.main(['--name', 'like-like', '--run-id', 'any', '--families', f"like-like={files['any']}", *common,
                        '--arch-config', json.dumps({**small, 'tokens': groups})])
    capsys.readouterr()
    hundred = ['--name', 'like-like', '--run-id', 'hundred', '--families', f"like-like={files['hundred']}", *common,
               '--iterations', '2', '--save-every', '1', '--load', str(first), '--arch-config',
               json.dumps({**small, 'tokens': [*groups, 'wand'], 'wand_share': 0.5})]
    optimize, updates = PPO.optimize, []

    def stopped_at_the_second(self, network, buffer):
        updates.append(1)
        if len(updates) == 2:
            raise KeyboardInterrupt
        return optimize(self, network, buffer)
    monkeypatch.setattr(PPO, 'optimize', stopped_at_the_second)
    second = train.main(hundred)
    said = capsys.readouterr().out
    assert 'widened with the token group(s) wand' in said and 'legal: 50% of the swings it plays' in said
    record = json.loads((second / 'run.json').read_text(encoding='utf-8'))
    # Link holds the rod here and never did in the parent's rooms: found, and set to 0 before the update.
    assert record['repair']['applied'] and 'rod' in record['repair']['met']['columns']['link'], record['repair']
    network, saved = registry.load_model(second)
    assert (saved['action_schema_version'], saved['obs_schema_version']) == (6, 15)
    assert network.config['wand_share'] == 0.5 and WAND_KEY in network.config.obs_spec
    # Resumed it goes on from its own weights: never repaired again, and its checkpoint still says what once was.
    monkeypatch.setattr(repair, 'warm_start', lambda *args, **kwargs: pytest.fail("a resumed run is not repaired"))
    assert train.main([*hundred, '--resume', 'like-like/hundred']) == second
    kept = [state['lab']['repaired'] for state in (saved, registry.load_checkpoint(second))]
    assert registry.load_checkpoint(second)['iterations'] == 2 and kept[0] == kept[1] and kept[0]['codes']['room_id']

    config = load_specialist(str(files['hundred']))
    played = evaluate_specialist(config, second, episodes_per_state=6, parallel=2, seed=3,
                                 states_dir=str(REPO_STATES_DIR), act='sample', clips='on', replays=tmp_path / 'plays')
    assert played['episodes'] == 6
    swings = []
    for path in sorted((tmp_path / 'plays').glob('*.tfreplay')):
        replay = _native.Replay(path.read_bytes())
        assert replay.meta['actions']['forms'][int(ActionKind.SWORD)] == ['', 'SPLIT', 'WAND', 'WAND-SPLIT']
        actions = np.asarray(replay.decisions()['action'])
        swings += [int(form) for kind, _, form in actions if ActionKind(int(kind)) in FORM_KINDS]
    assert any(form >= 2 for form in swings), "at half its swings, the wand was used"
    with pytest.raises(registry.SchemaMismatchError, match="plays with the magic wand"):
        evaluate_specialist(load_specialist(str(files['any'])), second, episodes_per_state=1,
                            states_dir=str(REPO_STATES_DIR))
    with pytest.raises(registry.SchemaMismatchError, match='knows nothing of the magic wand'):
        evaluate_specialist(config, first, episodes_per_state=1, states_dir=str(REPO_STATES_DIR))

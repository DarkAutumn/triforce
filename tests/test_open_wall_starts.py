"""8x3e's starts beside its own hole (``scripts/open_wall_starts.py``): which moments they are, and the switch that draws
them (``specialists/d3first/_open_wall_starts.yaml``), off in every task."""

import importlib.util
import json
from pathlib import Path

import pytest

from triforce import _native, inputs
from triforce.lab import collect
from triforce.lab.collect import task_yaml
from triforce.specialist import load_specialist, task_files

from .conftest import REPO_STATES_DIR, require_state

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('open_wall_starts', ROOT / 'scripts' / 'open_wall_starts.py')
starts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(starts)
PART, ROOM = 'darknut@d3first', 'darknut@d3first[5x05]'


def room(x=0x78, y=0x5D, doors=0x08, darknuts=1, dying=0):
    ram = bytearray(0x800)
    ram[starts.LINK_X], ram[starts.LINK_Y], ram[starts.OPENED_DOORS] = x, y, doors
    for slot in range(1, 1 + darknuts + dying):
        ram[starts.OBJ_TYPE + slot], ram[starts.OBJ_HEALTH + slot] = 0x0C, 0x80
        ram[starts.OBJ_SPAWN + slot] = 0x10 if slot > darknuts else 0
    return bytes(ram)


def test_the_moment_is_the_open_wall_and_link_in_the_n_half():
    assert starts.by_the_open_wall(room()) and starts.by_the_open_wall(room(x=0x20, y=0x8D, darknuts=6))
    assert starts.by_the_open_wall(room(darknuts=0, dying=2)), "the fight won: seven of the 91 left then"
    assert not starts.by_the_open_wall(room(y=0x8E)), "the S half"
    assert not starts.by_the_open_wall(room(y=0x5C)), "in the hole already"
    assert not starts.by_the_open_wall(room(doors=0x07)), "the N wall shut"
    assert starts.distance(room(x=0x70, y=0x6D)) == 16 and starts.darknuts_alive(room(darknuts=3, dying=1)) == 3


def test_the_walls_hole_is_where_the_builder_looks_and_costs_a_failure(tmp_path):
    """The walked room: the N wall shut and no way of the route; from the hole's foot, the wall opened as the game marks it
    (asm:CurOpenedDoors), Link walks N out into 8x2e."""
    path = require_state(starts.DOOR)
    game = _native.Game(seed=0)
    state = game.load(str(path), randomize_rng=False, controllable=True)
    assert tuple(state.full_location) == (starts.LEVEL, starts.ROOM, False)
    assert state.room['doors']['N'] == 'bomb'
    assert not state.ram[starts.OPENED_DOORS] & starts.NORTH
    for slot in range(1, 12):
        game.write(starts.OBJ_TYPE + slot, 0)
    for address, value in ((starts.OPENED_DOORS, starts.NORTH), (starts.LINK_X, starts.HOLE[0]),
                           (starts.LINK_Y, starts.HOLE[1])):
        game.write(address, value)
    game.apply_ram({})
    beside = tmp_path / f'{starts.DOOR[:-2]}_h1_1.state'
    beside.write_bytes(game.snapshot().state_file())
    for _ in range(2):
        game.act('MOVE N 8')
    assert game.read(0xEB) == 0x2E
    # Training pays that step as a failure that ends the episode: nothing is bootstrapped past it.
    fields = load_specialist(task_yaml(PART)).to_dict()
    fields.update(ram_randomization={}, curriculum={'enabled': False})
    env = _native.Env(_native.SpecialistConfig.from_json(json.dumps(fields)), strict_actions=False, explicit_starts=True,
                      exact_starts=True)
    env.reset(seed=1, options={'start_state': str(beside)})
    for _ in range(4):
        _, reward, terminated, truncated, info = env.step('MOVE N 8')
        if terminated or truncated:
            break
    assert (terminated, truncated, info['ending'], info['outcome']) == (True, False, 'exit-wrong', 'soft-failure')
    assert -22 < reward < -19
    assert _native.game_rooms('d3first')[(starts.LEVEL, starts.ROOM, False)]['exits']['N']['bomb_wall']
    step = next(s for s in _native.route_steps('d3first') if (s['level'], s['room']) == (starts.LEVEL, starts.ROOM))
    assert (step['entry'], step['exit'], step['specialist']) == (starts.ENTRY, 'E', starts.FAMILY)


def test_a_measured_game_is_no_start(tmp_path, monkeypatch):
    records = tmp_path / 'route-po.jsonl'
    records.write_text(json.dumps({'seed': 2500, 'rooms': []}) + '\n')
    (tmp_path / 'route-po').mkdir()
    monkeypatch.setattr('triforce.jobs.require_job', lambda: None)
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    with pytest.raises(SystemExit, match='seed 2500, a measured game'):
        starts.main([str(records), '--out', str(tmp_path / 'out')])


def _track(folder: Path, kind: str, start: str, name: str):
    track = folder / f'{start}~phase-{name}'
    track.mkdir(parents=True)
    (track / 'trajectory.json').write_text(json.dumps({'start_state': start, 'success': True, 'phase': kind}))
    (track / '0000.state').write_bytes(b'')


def test_the_switch_draws_these_alone_and_is_off_in_every_task(tmp_path):
    """No task draws the open wall's starts (0 of 2.0.6.1's 5,000 games left by the hole). The two that draw a kind of start by
    name draw another: ow-ghini the way to 0x31's wrap, wizzrobe 9x10's push (`scripts/taught_ways.py`, 2.1.0.0)."""
    drawn = {path.stem: load_specialist(str(path)).to_dict()['curriculum'].get('phase_kinds')
             for path in task_files(ROOT / 'specialists' / 'd3first')}
    assert {family: kinds for family, kinds in drawn.items() if kinds} == {'ow-ghini': ['wrap'], 'wizzrobe': ['push']}
    overlay = tmp_path / 'darknut.yaml'
    folder = ROOT / 'specialists' / 'd3first'
    overlay.write_text(json.dumps({'extends': [task_yaml(PART), str(folder / '_open_wall_starts.yaml')]}))
    on = load_specialist(str(overlay))
    assert on.to_dict()['curriculum']['phase_starts'] == 0.15 and starts.PHASE in inputs.PHASE_KINDS
    tracks = tmp_path / 'tracks'
    _track(tracks, 'clear', starts.DOOR, 'clear0')
    _track(tracks, starts.PHASE, starts.DOOR, 'wall0007v221')
    on = on.replace(curriculum={**on.to_dict()['curriculum'], 'trajectories': str(tracks)})
    assert list(inputs.seed_phase_tracks(on, tracks, REPO_STATES_DIR)) == [f'{starts.DOOR}~phase-wall0007v221']
    # The Olive Garden's own teacher trains on the same task and has no such start: it draws none and says so.
    garden = collect.room_task(on, ROOM, [PART, ROOM], REPO_STATES_DIR).to_dict()['curriculum']
    assert garden['enabled'] and 'phase_starts' not in garden and 'phase_kinds' not in garden
    rest = collect.room_task(on, PART, [PART, ROOM], REPO_STATES_DIR).to_dict()['curriculum']
    assert rest['phase_starts'] == pytest.approx(0.15) and rest['phase_kinds'] == [starts.PHASE]

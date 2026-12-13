"""2.0.4.0 (T4): ``scripts/phase_starts.py``, the state at a room's clear as a one-point phase track. The kinds after
the clear by the room's facts; the clear on 7x0d's explorer track checked against the game's RAM (the five
Wallmasters gone, the Bubbles alive, the block not pushed); what it writes is what the native curriculum draws."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from triforce import _native, paths
from triforce.paths import STATES_DIR

from .conftest import require_rom

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location('phase_starts', ROOT / 'scripts' / 'phase_starts.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


phase = _script()


def _room(**facts):
    base = {'all_dead': True, 'enemies_remaining': 0, 'enemies_dying': 0, 'has_push_block': False,
            'push_block_done': False, 'has_item': False, 'item_taken': False, 'item_id': None, 'doors': {}}
    return {**base, **facts}


def test_what_is_left_after_the_clear():
    step = SimpleNamespace(exit='cave', treasure=None)
    assert phase.after_clear(_room(has_push_block=True), step) == ['block', 'stairs']
    assert phase.after_clear(_room(has_push_block=True, push_block_done=True), step) == ['stairs']
    step = SimpleNamespace(exit='N', treasure=None)
    assert phase.after_clear(_room(has_item=True, doors={'N': 'shutter', 'S': 'open'}), step) == ['item', 'shutter']
    assert phase.after_clear(_room(has_item=True, item_taken=True, doors={'S': 'shutter', 'N': 'open'}), step) == []
    # A treasure the route leaves (routes.yaml `treasure: skip`/`refuse`) is nothing to do.
    assert phase.after_clear(_room(has_item=True), SimpleNamespace(exit='N', treasure='skip')) == []


def test_door_paths_read_ordinary_tracks_of_the_door_only(tmp_path):
    for name, meta, points in [('d3first_7_0dw_0', {'start_state': 'd3first_7_0dw_0', 'success': True}, 5),
                               ('d3first_7_0dw_0~s3', {'start_state': 'd3first_7_0dw_0.state', 'success': True}, 4),
                               ('d3first_7_0dw_0~bad', {'start_state': 'd3first_7_0dw_0', 'success': False}, 4),
                               ('d3first_7_0dw_0~phase-clear0', {'start_state': 'd3first_7_0dw_0', 'success': True,
                                                                 'phase': 'clear'}, 1),
                               ('d3first_1_45w_0', {'start_state': 'd3first_1_45w_0', 'success': True}, 4)]:
        (tmp_path / name).mkdir()
        (tmp_path / name / 'trajectory.json').write_text(json.dumps(meta))
        for i in range(points):
            (tmp_path / name / f'{i:04d}.state').write_bytes(b'')
    found = phase.door_paths(tmp_path, 'd3first_7_0dw_0')
    assert [(name, len(points)) for name, points in found] == [('d3first_7_0dw_0', 5), ('d3first_7_0dw_0~s3', 4)]


def test_7x0d_clear_is_the_games_clear_and_the_curriculum_draws_it(tmp_path):
    """Game truth: on wallmaster's 7x0d explorer track (the store's trajectories; skipped without them), the clear is
    the first point with Link in 7:0x0d, no Wallmaster ($27) object left after five were there, the three Bubbles
    alive and the block not pushed; the point before still had a Wallmaster. The phase track written there loads in
    the native curriculum of the task's seeds at `phase_starts` > 0 although the task declares 7x0d untracked."""
    require_rom()
    folder = Path(paths.data_dir('trajectories')) / 'wallmaster'
    if not (folder / 'd3first_7_0dw_0' / 'trajectory.json').is_file():
        pytest.skip(f'no 7x0d track in {folder}')
    steps = phase.door_steps('d3first')
    step = steps['d3first_7_0dw_0']
    assert (step.level, step.room, step.exit, step.clear) == (7, 0x0d, 'cave', True)
    points = phase.door_paths(folder, 'd3first_7_0dw_0')[0][1]
    game = _native.Game(seed=0, states_dir=str(STATES_DIR))
    index, kinds = phase.find_clear(game, points, step)
    assert kinds == ['block', 'stairs']

    def objects(i):
        state = game.load(str(points[i]), randomize_rng=False, controllable=True)
        ram = bytes(state.ram)
        types = [ram[0x34F + slot] for slot in range(1, 0x0C)]
        return tuple(state.full_location), types.count(0x27), sum(t in (0x2B, 0x2C, 0x2D) for t in types), state

    assert objects(0)[:3] == ((7, 0x0d, False), 5, 3)
    here, wallmasters, bubbles, state = objects(index)
    assert (here, wallmasters, bubbles) == ((7, 0x0d, False), 0, 3)
    assert not state.room['push_block_done'] and state.room['enemies_dying'] == 0
    assert objects(index - 1)[1] == 1, 'the point before: the last Wallmaster still in its slot'

    out = tmp_path / 'wallmaster'
    track = phase.write_phase(out, 'd3first_7_0dw_0', 0, points, index, kinds,
                              {'path': 'd3first_7_0dw_0', 'index': index, 'finish': len(points) - index})
    assert (track / '0000.state').read_bytes() == points[index].read_bytes()
    assert (track / 'entry.state').read_bytes() == points[0].read_bytes()
    phase.clear_old(out, 'd3first_7_0dw_0')
    assert not track.exists()
    track = phase.write_phase(out, 'd3first_7_0dw_0', 0, points, index, kinds,
                              {'path': 'd3first_7_0dw_0', 'index': index, 'finish': len(points) - index})
    # Every reset at a phase share of 1 starts there, as a moment inside the room: the fight over, the block to push.
    on = _native.CurriculumSpec(str(out), str(tmp_path / 'progress.json'), fraction=0.0, phase_fraction=1.0)
    env = _native.Env(_task('wallmaster@d3first'), curriculum=on)
    for seed in range(3):
        env.reset(seed=seed)
        ram = bytes(env.state.ram)
        assert tuple(env.state.full_location) == (7, 0x0d, False)
        assert [ram[0x34F + slot] for slot in range(1, 0x0C)].count(0x27) == 0
        assert env.state.room['has_push_block'] and not env.state.room['push_block_done']


def _task(key):
    from triforce.lab.collect import task_yaml  # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist  # pylint: disable=import-outside-toplevel
    return load_specialist(task_yaml(key))

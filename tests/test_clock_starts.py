"""7x0d's starts under the clock (``scripts/clock_starts.py``): which moments they are, and the switch that draws them
(``specialists/d3first/_clock_starts.yaml``), whose way out is paid as a success."""

import importlib.util
import json
from pathlib import Path

import pytest

from triforce import _native, inputs
from triforce.lab.collect import task_yaml
from triforce.specialist import load_specialist

from .conftest import require_state

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('clock_starts', ROOT / 'scripts' / 'clock_starts.py')
starts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(starts)


def test_the_moment_is_the_first_decision_with_the_clocks_retreat():
    fight = {'frame': 10, 'retreats': [], 'next_rooms': []}
    out = {'frame': 31, 'retreats': [starts.BACK], 'next_rooms': []}
    assert starts.moment([fight, out], [10, 20, 30, 40, 50]) == 3
    assert starts.moment([fight], [10, 20]) is None
    ram = bytearray(0x800)
    for slot, (state, spawn) in enumerate([(0, 0), (1, 0), (1, 0x11)], start=1):
        ram[starts.OBJ_TYPE + slot], ram[starts.OBJ_STATE + slot] = starts.WALLMASTER, state
        ram[starts.OBJ_SPAWN + slot] = spawn
    assert starts.hands(bytes(ram)) == {'waiting': 1, 'out': 1}, "the dying one is none"


def test_a_measured_game_is_no_start(tmp_path, monkeypatch):
    (tmp_path / '00002500-win.tfreplay').write_bytes(b'')
    monkeypatch.setattr('triforce.jobs.require_job', lambda: None)
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    with pytest.raises(SystemExit, match='seed 2500, a measured game'):
        starts.main([str(tmp_path), '--harvest', str(tmp_path), '--out', str(tmp_path / 'out')])


def test_a_measured_arrival_stops_the_build_before_its_workers(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    starts.refuse_measured(Path('a.tfreplay'), 'd3first_7_0dw_h42999_169')
    for arrival in ('d3first_7_0dw_h43000_169', 'd3first_7_0cs_h40002_168', ''):
        with pytest.raises(SystemExit, match='no 7x0d arrival of a training game'):
            starts.refuse_measured(Path('a.tfreplay'), arrival)


def test_the_switch_draws_a_start_and_pays_the_way_out(tmp_path):
    """The room as walked with the clock set, filed as the script files a start: the reset draws it, Link still under
    the clock, and out W the episode ends a success."""
    path = require_state(starts.DOOR)
    game = _native.Game(seed=0)
    game.load(str(path), randomize_rng=False, controllable=True)
    entry = game.snapshot().state_file()
    game.act('MOVE E 16')
    game.act('MOVE E 16')
    game.write(starts.INV_CLOCK, 1)
    game.apply_ram({})
    track = tmp_path / 'tracks' / f'{starts.DOOR}{starts.TAG}1'
    track.mkdir(parents=True)
    (track / '0000.state').write_bytes(game.snapshot().state_file())
    (track / 'entry.state').write_bytes(entry)
    (track / 'trajectory.json').write_text(json.dumps(
        {'start_state': starts.DOOR, 'success': True, 'phase': starts.PHASE, 'steps': 1, 'actions': []}))
    overlay = tmp_path / 'wallmaster.yaml'
    switch = ROOT / 'specialists' / 'd3first' / '_clock_starts.yaml'
    overlay.write_text(json.dumps({'extends': [task_yaml(starts.KEY), str(switch)]}))
    on = load_specialist(str(overlay))
    fields = on.to_dict()
    assert fields['curriculum']['phase_starts'] == 0.15 and fields['endings']['clock-out'] == 'success'
    assert list(inputs.seed_phase_tracks(on, track.parent, path.parent)) == [track.name]
    on = on.replace(ram_randomization={}, start_states=[starts.DOOR])
    drawn = _native.CurriculumSpec(str(track.parent), str(tmp_path / 'progress.json'), fraction=0.0, phase_fraction=1.0)
    env = _native.Env(on, curriculum=drawn, strict_actions=False)
    env.reset(seed=1)
    assert env.state.ram[starts.INV_CLOCK] == 1
    for _ in range(40):
        _, _, terminated, truncated, info = env.step('MOVE W 4')
        if terminated or truncated:
            break
    assert (terminated, info['ending'], info['outcome']) == (True, 'clock-out', 'success')

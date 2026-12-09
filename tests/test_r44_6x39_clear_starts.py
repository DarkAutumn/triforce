"""2.0.4.0, plan item 81 (``~/zelda/research/6x39.md``): 6x39's clear starts
(``scripts/experiments/r44_6x39_clear_starts.py``), the machine at the clear of 2.0.3.0's own games filed as T4's
one-point phase tracks. Game truth from a real replay: the start is the replay's own machine at the clear (every byte
of RAM), Link where the game had him, every Vire dead and the E shutter to leave by; a training reset of the vire
overlay draws it and lands there."""

import importlib.util
import json
from pathlib import Path

import pytest

from triforce import _native, inputs
from triforce.specialist import load_specialist

from .conftest import REPO_STATES_DIR, require_rom

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'experiments' / 'r44_6x39_clear_starts.py'
OVERLAY = ROOT / 'experiments' / 'r44' / 'vire-6x39.yaml'
DOOR = 'd3first_6_39n_0'
# Seed 1443 of 2.0.3.0's fresh games (the store's replays/2.0.3.0/1000/route-po-fresh/00001443-stuck.tfreplay, copied
# into the corpus): stuck in 6x39 after the clear (2000 steps); the last Vire killed by the E wall below the door, the
# clear at frame 93875 (7 frames after the objective turned MOVE at 93868) with Link at ($D0, $92).
STUCK = ROOT / 'corpus' / 'replays' / '2.0.3.0-fresh-1443-6x39-stuck.tfreplay'


@pytest.fixture(scope='module')
def builder():
    spec = importlib.util.spec_from_file_location('r44_6x39_clear_starts', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_slow_visit_and_a_fixed_draw_of_the_others(builder):
    rows = [{'seed': s, 'entry': 10, 'index': 3, 'clear': 100, 'post': post}
            for s, post in [(1, 300), (2, 700), (3, 310), (4, 601), (5, 600), (6, 320)]]
    rows += [{'seed': 7, 'entry': 10, 'index': 3, 'clear': None, 'post': None},     # never cleared: no start
             {'seed': 8, 'entry': 10, 'index': None, 'clear': 100, 'post': 900}]     # no visit record
    chosen = builder.choose(rows, 600, 2, 44)
    assert [r['seed'] for r in chosen if r['chosen'] == 'slow'] == [2, 4]
    drawn = [r['seed'] for r in chosen if r['chosen'] == 'random']
    assert len(drawn) == 2 and set(drawn) <= {1, 3, 5, 6}
    assert chosen == builder.choose(list(reversed(rows)), 600, 2, 44), 'the same draw whatever the order read'
    assert len(builder.choose(rows, 600, 10, 44)) == 6


def test_a_clear_start_is_the_games_machine_and_a_reset_lands_there(builder, tmp_path):
    require_rom()
    replay = STUCK
    [visit] = builder.visits(replay)
    assert (visit['seed'], visit['clear']) == (1443, 93868) and visit['post'] > 8000
    out = tmp_path / 'vire'
    row = builder.build_one({**visit, 'chosen': 'slow'}, out)
    assert row.get('written') == f'{DOOR}~phase-clearG1443', row
    track = out / row['written']
    meta = json.loads((track / 'trajectory.json').read_text())
    assert (meta['start_state'], meta['phase'], meta['after'], meta['steps'], meta['success']) == \
        (DOOR, 'clear', ['shutter'], 1, True)
    source = meta['source']
    assert (source['clear_frame'], source['link']) == (93875, [0xD0, 0x92])

    # The start is the replay's own machine at that frame, every byte, with no monster left.
    player = _native.ReplayPlayer(replay.read_bytes())
    player.seek(source['clear_frame'])
    game = bytes(player.ram())
    loader = _native.Game(seed=0)
    state = loader.load(str(track / '0000.state'), randomize_rng=False, controllable=True)
    assert bytes(state.ram) == game
    assert tuple(state.full_location) == (6, 0x39, False)
    assert state.room['all_dead'] and state.room['enemies_dying'] == 0 and state.room['doors']['E'] == 'shutter'
    entry = loader.load(str(track / 'entry.state'), randomize_rng=False, controllable=True)
    assert entry.ram[0x658] == game[0x658], 'the entry: the arrival, its bag'

    # The overlay draws it: at a phase share of 1 every reset starts at the clear, Link where the game had him, the
    # objective the E door.
    config = load_specialist(str(OVERLAY))
    assert inputs.phase_share(config) == 0.2
    assert inputs.seed_phase_tracks(config, out, REPO_STATES_DIR) == {row['written']: DOOR}
    on = _native.CurriculumSpec(str(out), str(tmp_path / 'progress.json'), fraction=0.0, phase_fraction=1.0)
    env = _native.Env(config, curriculum=on, states_dir=str(REPO_STATES_DIR))
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        ram = bytes(env.state.ram)
        assert tuple(env.state.full_location) == (6, 0x39, False)
        assert [ram[0x70], ram[0x84]] == source['link']
        assert env.state.room['all_dead']
        objective = dict(zip(_native.OBJECTIVE_FEATURES, obs['objective']))
        assert objective['objective_MOVE'] == 1 and objective['next_room_E'] == 1

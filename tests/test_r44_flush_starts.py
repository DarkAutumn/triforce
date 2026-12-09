"""2.0.4.0 T1: 7x0d's flush starts (``scripts/experiments/r44_7x0d_flush_starts.py``), built in the emulator from the
walked door state filed as a harvested arrival: one start a wall, each a one-point phase track whose state keeps the
arrival's hearts and bag, holds Link on his spot, and brings the next hand out of that wall (the game's
asm:Wallmaster_Update, the counters' ``hand_out_<wall>``)."""

import importlib.util
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from triforce import _native

from .conftest import REPO_STATES_DIR, require_state

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'experiments' / 'r44_7x0d_flush_starts.py'
DOOR = 'd3first_7_0dw_0'
WAIT = 'WAIT 16'


@pytest.fixture(scope='module')
def builder():
    spec = importlib.util.spec_from_file_location('r44_7x0d_flush_starts', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ring_routes_and_the_safety_rule(builder):
    """The waypoints run round the ring (the W column, the top or bottom row, the E column) and end on the spot; a
    MOVE goes across only on the top or bottom row; an arrival with a hand on Link, Link held or knocked back is
    refused."""
    assert builder.route('E', 0x8D, 'top') == [(0x20, 0x5D), (0xD0, 0x5D), (0xD0, 0x8D)]
    assert builder.route('E', 0xAD, 'back') == [(0x20, 0xBD), (0xD0, 0xBD), (0xD0, 0x95), (0xD0, 0xAD)]
    assert builder.route('N', 0x60, 'back') == [(0x20, 0x5D), (0x78, 0x5D), (0x60, 0x5D)]
    assert builder.route('W', 0x7D, 'back-s') == [(0x20, 0x95), (0x20, 0x7D)]
    assert builder.action(0x20, 0x8D, 0x20, 0x5D) == 'MOVE N 16'
    assert builder.action(0x30, 0x5D, 0xD0, 0x5D) == 'MOVE E 16'
    assert builder.action(0x30, 0x8D, 0xD0, 0x5D) == 'MOVE N 16', 'off the rows: along first'
    ram = bytearray(0x800)
    ram[builder.LEVEL], ram[builder.ROOM], ram[builder.GAME_MODE] = 7, 0x0D, builder.PLAY
    ram[builder.LINK_X], ram[builder.LINK_Y] = 0xD0, 0x8D
    ram[builder.OBJ_TYPE + 4] = builder.WALLMASTER
    assert builder.acceptable(bytes(ram))
    touching = bytearray(ram)
    touching[builder.OBJ_STATE + 4], touching[builder.OBJ_X + 4], touching[builder.OBJ_Y + 4] = 1, 0xD8, 0x95
    knocked = bytearray(ram)
    knocked[builder.SHOVE_DIR] = 2
    held = bytearray(ram)
    held[builder.LINK_STATE] = builder.HALTED
    assert not any(builder.acceptable(bytes(r)) for r in (touching, knocked, held))


def test_one_start_a_wall_from_a_real_arrival(builder, tmp_path):
    require_state(DOOR)
    arrivals = tmp_path / 'harvested' / 'wallmaster'
    arrivals.mkdir(parents=True)
    arrival = arrivals / 'd3first_7_0dw_h1_171.state'
    shutil.copy(Path(REPO_STATES_DIR) / f'{DOOR}.state', arrival)
    seeded = _native.Env(builder.builder_config(arrivals), strict_actions=False, explicit_starts=True)
    with pytest.raises(SystemExit, match='not taken as a harvested start'):
        builder.check_harvested(seeded, [arrival])       # an env without a pool draws the task's values
    summary = builder.build(tmp_path / 'out', arrivals, 1, 7)
    assert summary['kept'] == {'E': 1, 'N': 1, 'W': 1}
    tracks = sorted((tmp_path / 'out' / 'wallmaster').iterdir())
    assert [t.name for t in tracks] == [f'{DOOR}~phase-flush{w}000' for w in 'ENW']
    fields = builder.load_specialist(builder.task_yaml('wallmaster@d3first')).to_dict()
    fields.update(start_states=['7_0d*_[0-9]'], ram_randomization={}, max_steps=6)
    config = _native.SpecialistConfig.from_json(json.dumps(fields))
    exact = _native.Env(config, strict_actions=False, explicit_starts=True, exact_starts=True, track_visits=True,
                        states_dir=str(REPO_STATES_DIR))
    exact.reset(seed=0, options={'start_state': str(arrival)})
    arrived = bytes(exact.state.ram)
    came = {}
    for track in tracks:
        meta = json.loads((track / 'trajectory.json').read_text())
        assert (meta['start_state'], meta['phase'], meta['steps'], meta['success']) == (DOOR, 'flush', 1, True)
        wall = meta['source']['wall']
        exact.reset(seed=0, options={'start_state': str(track / 'entry.state')})
        entry = bytes(exact.state.ram)
        assert (entry[0x70], entry[0x658]) == (arrived[0x70], arrived[0x658]), "the entry: the arrival, its bag"
        exact.reset(seed=0, options={'start_state': str(track / '0000.state')})
        ram = bytes(exact.state.ram)
        assert [ram[0x70], ram[0x84]] == meta['source']['spot']
        assert builder.DIRS[ram[0x98]] == meta['source']['facing'] in builder.ALONG[wall]
        assert (ram[0x66F], ram[0x670], ram[0x658]) == (arrived[0x66F], arrived[0x670], arrived[0x658]), \
            "the arrival's hearts and bombs, no draw written"
        assert sorted(h[0] for h in meta['source']['hands_out']) == sorted(
            builder.WALL_NAMES[(ram[builder.OBJ_STEP + s] >> 4) & 3] for s in range(1, 0x0C)
            if ram[builder.OBJ_TYPE + s] == builder.WALLMASTER and ram[builder.OBJ_STATE + s] == 1
            and ram[builder.OBJ_META + s] < 0x10)
        exact.take_visits()
        for _ in range(6):         # Link stands: a hand comes only out of his wall (or he is taken first)
            _, _, terminated, truncated, _ = exact.step(WAIT)
            if terminated or truncated:
                break
        visit = exact.take_visits()[0]
        before = Counter(h[0] for h in meta['source']['hands_out'])    # the visit starts with these out
        came[wall] = {side: visit[f'hand_out_{side.lower()}'] - before[side] for side in 'NSWE'}
        assert sum(came[wall].values()) == came[wall][wall], (track.name, came[wall])
    assert came['N']['N'] + came['E']['E'] >= 1, f"a hand out of the E or N wall, by the game: {came}"

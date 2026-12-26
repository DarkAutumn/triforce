"""The two scripted ways (``scripts/taught_ways.py``): 0x31's screen wrap from its walked door, 9x10's block pushed W from
the corridor; what is written loads as a phase start and as demonstrations of the task."""

import importlib.util
import json
from pathlib import Path

from triforce import _native, inputs
from triforce.demos import load_demos

from .conftest import require_state

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('taught_ways', ROOT / 'scripts' / 'taught_ways.py')
ways = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ways)
CLIP = list(_native.ACTION_KINDS).index('CLIP')


def test_0x31_is_wrapped_and_its_starts_stand_on_the_way(tmp_path):
    path = require_state('d3first_0_31n_0')
    arrival = tmp_path / 'd3first_0_31n_h7_1.state'
    arrival.write_bytes(Path(path).read_bytes())
    done = ways._wrap((arrival, tmp_path / 'out', 1))       # pylint: disable=protected-access
    assert 'dropped' not in done, done
    texts = [text for _, text in done['rows']]
    assert texts.count('CLIP W') == 1 and texts[-1].startswith('MOVE E') and texts[0].startswith('MOVE S')
    assert done['frames'] < 230, "the walk across takes about 300"
    tracks = sorted((tmp_path / 'out' / 'ow-ghini').iterdir())
    kinds = [json.loads((t / 'trajectory.json').read_text())['source'] for t in tracks]
    assert [k['where'] for k in kinds] == ['edge', 'side']
    assert kinds[0]['link'][1] in ways.WRAP_ROWS and kinds[1]['link'][1] < ways.WRAP_ROWS[0]
    assert 'wrap' in inputs.PHASE_KINDS and 'push' in inputs.PHASE_KINDS
    file = tmp_path / 'mined-0_31n.npz'
    assert ways.save_rows(file, [done['rows']], 'ow-ghini') == len(texts)
    _, masks, actions = load_demos([file])
    assert len(masks) == len(texts) and int((actions[:, 0] == CLIP).sum()) == 1


def test_9x10s_block_is_pushed_from_the_corridor(tmp_path):
    """SETUP (RAM writes): the room entered from its walked door, its monsters removed, Link at the C's mouth."""
    game = _native.Game(seed=0)
    game.load(str(require_state('d3first_9_10s_0')), randomize_rng=False, controllable=True)
    for _ in range(40):
        for slot in range(1, 11):
            game.write(0x34F + slot, 0)
        game.act('WAIT N 4')
        if game.read(ways.ALL_DEAD):
            break
    game.write(ways.LINK_X, 0x40)
    game.write(ways.LINK_Y, 0x8D)
    game.apply_ram({})
    start = tmp_path / 'd3first_9_10s_h1_1.state'
    start.write_bytes(game.snapshot().state_file())
    env = ways.exact_env('wizzrobe')
    way = ways.Way(env, env.reset(seed=0, options={'start_state': str(start)})[0])
    ram = env.state.ram
    assert ways.cleared(ram)
    trips = ways.Block(ram).trips()
    assert min(trips, key=trips.get) == 'W' and trips['W'] < trips['E']
    ways.push_west(way)
    assert way.success() and any(text.startswith('MOVE W') for _, text in way.rows)
    assert int(env.snapshot().total_frames) < 400, "the E push takes 60 more"

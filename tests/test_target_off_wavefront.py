"""M28 (Stage85, Dec 7): the ``target`` observation for Link standing off the wavefront. The stage-1 team's moblin
teacher leaves 0:0x4d W on row $75; entering 0:0x4c from E there, Link stands over the E edge's trees, a tile the
room's grid calls a wall, and the wavefront (and the press point's tile) has no distance for him. The target was blank
there (no direction, distance at its ceiling) and the octorok teacher walked back out E in half the whole routes. Now
the first step is the offered one that reaches the nearest wavefront tile in a straight line (S, two tiles, onto the
edge's open rows), the distance that tile's plus the steps (``env::observation::off_wavefront_step``)."""

from pathlib import Path

import numpy as np

from triforce import _native
from triforce.lab.collect import task_yaml
from triforce.specialist import load_specialist

from .conftest import REPO_STATES_DIR, require_state

ARRIVAL = Path(__file__).parent / 'fixtures' / 'd3first_0_4ce_h1000_89.state'   # harvest-gen3t, seed 1000
WALK = 'd3first_0_4ce_0'                                                        # the walk's door: row $85


def _first(state: str):
    env = _native.Env(load_specialist(task_yaml('ow-octorok@d3first')), strict_actions=False, explicit_starts=True,
                      states_dir=str(REPO_STATES_DIR))
    obs, _ = env.reset(seed=0, options={'start_state': state})
    return env, np.asarray(obs['target'])


def test_link_entering_0x4c_over_the_edges_trees_is_given_the_step_onto_the_open_rows():
    env, target = _first(str(ARRIVAL))
    ram = bytes(env.state.ram)
    assert (ram[0x70], ram[0x84]) == (0xF0, 0x75)                   # the team's row, not the walk's
    assert target[:4].tolist() == [0.0, 1.0, 0.0, 0.0]               # S
    assert 0.0 < target[4] < 1.0                                    # a distance under the ceiling
    # Two steps S put him on the wavefront, where the walk down it takes over.
    for _ in range(2):
        obs, *_ = env.step('MOVE S 8')
    assert np.asarray(obs['target'])[:4].any()


def test_the_walks_row_keeps_its_target():
    require_state(WALK)
    _, target = _first(WALK)
    assert target[:4].tolist() == [0.0, 0.0, 1.0, 0.0]               # W, as before the change

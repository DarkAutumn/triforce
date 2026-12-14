"""M28 (Stage85, Dec 7): the ``target`` observation where the mask and the wavefront disagreed on a vertical step. The
stage-1 team's moblin teacher leaves 0:0x4d W on row $75; entering 0:0x4c from E there, Link stands above the E
edge's $DD/$DF pair (row 9). The game (and the mask) let him step S through it, reading the larger tile value with the
overworld override; the wavefront's own rule wanted both tiles walkable, so his tile was off it and the target blank
(no direction, distance at its ceiling): the octorok teacher walked back out E in half the whole routes. Both now use
``zelda::room::Room::is_vertical_walkable``.

The fixture is a harvested arrival (``python -m triforce.arrivals harvest --model gen3-teachers`` of gen3-teachers'
whole games from power on, seeds 1000-1299; the file of seed 1000 at route step 89); harvest it again if the state
format moves."""

from pathlib import Path

import numpy as np

from triforce import _native
from triforce.lab.collect import task_yaml
from triforce.specialist import load_specialist

from .conftest import REPO_STATES_DIR, require_rom, require_state

ARRIVAL = Path(__file__).parent / 'fixtures' / 'd3first_0_4ce_h1000_89.state'
WALK = 'd3first_0_4ce_0'                                                        # the walk's door: row $8D


def _first(state: str):
    require_rom()
    env = _native.Env(load_specialist(task_yaml('ow-octorok@d3first')), strict_actions=False, explicit_starts=True,
                      states_dir=str(REPO_STATES_DIR))
    obs, _ = env.reset(seed=0, options={'start_state': state})
    return env, np.asarray(obs['target'])


def test_link_entering_0x4c_above_the_edges_override_pair_is_on_the_wavefront():
    env, target = _first(str(ARRIVAL))
    ram = bytes(env.state.ram)
    assert (ram[0x70], ram[0x84]) == (0xF0, 0x75)                   # the team's row, not the walk's
    assert target[:4].tolist() == [0.0, 1.0, 0.0, 0.0]               # S, through the pair
    assert round(float(target[4]) * 32) == 28
    obs, *_ = env.step('MOVE S 8')
    after = np.asarray(obs['target'])
    assert bytes(env.state.ram)[0x84] > 0x75                        # he moved
    assert round(float(after[4]) * 32) < 28 and after[:4].any()


def test_the_walks_row_keeps_its_target():
    """The walk's own entry (NoPickup's walk, Dec 13: row $8D; Walk58's was $85 with the target W) is on the
    wavefront: a direction and a distance under the ceiling."""
    require_state(WALK)
    env, target = _first(WALK)
    assert bytes(env.state.ram)[0x84] == 0x8D
    assert target[:4].tolist() == [1.0, 0.0, 0.0, 0.0] and round(float(target[4]) * 32) == 27   # N

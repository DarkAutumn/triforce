"""Clump58 (docs/experiments/round40.md §7e): `reward.clump_spot` in the real environment.

Link walks from the Olive Garden's E door (5:0x05, six Blue Darknuts, a kill-all room: the objective is FIGHT) to the
clump spot, where he and his mirror, the monsters' two chase targets, meet (`zelda::clump`). Every step that loses no
health and keeps the fight going pays `pull` times the fall of the squares he stands outside the spot; with the key
off (the default) nothing is paid."""

import math

import pytest

from .conftest import REPO_STATES_DIR, require_rom

LINK_X, LINK_Y = 0x70, 0x84


def squares_out(x, y):
    """Squares (16 pixels) from Link's corner to the spot (X 120-128, Y 117-141, `zelda::clump`)."""
    return math.hypot(max(120 - x, x - 128, 0), max(117 - y, y - 141, 0)) / 16.0


@pytest.mark.parametrize('pull', [0.05, 0.0])
def test_the_walk_to_the_clump_spot_is_paid_by_the_squares_it_gains(pull):
    require_rom()
    from triforce._native import Env, SpecialistConfig
    base = SpecialistConfig.load('specialists/d3first/darknut.yaml')
    reward = dict(base.to_dict()['reward'])
    if pull:
        reward['clump_spot'] = {'pull': pull, 'kill': 0.5}
    env = Env(base.replace(reward=reward), explicit_starts=True, strict_actions=False, seed=0,
              states_dir=str(REPO_STATES_DIR))
    env.reset(seed=3, options={'start_state': 'd3first_5_05e_0'})
    ram = bytes(env.state.ram)
    at = (ram[LINK_X], ram[LINK_Y])
    paid = 0
    for way in ['W'] * 6 + ['N']:
        _, _, terminated, truncated, info = env.step(f'MOVE {way} 16')
        ram = bytes(env.state.ram)
        now = (ram[LINK_X], ram[LINK_Y])
        got = info['rewards'].get('reward-clump-spot', 0.0) + info['rewards'].get('penalty-clump-spot', 0.0)
        if not pull:
            assert got == 0.0, info['rewards']
        elif 'penalty-lost-health' not in info['rewards']:
            assert got == pytest.approx(pull * (squares_out(*at) - squares_out(*now))), (at, now, info['rewards'])
            paid += got > 0
        at = now
        if terminated or truncated:
            break
    if pull:
        assert paid >= 3 and squares_out(*at) < squares_out(224, 141), (paid, at)

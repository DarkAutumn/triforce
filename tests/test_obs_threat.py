"""Observation schema 8 (round40.md "Observation v7's danger block"): ``entity_threat`` is ``_native.threat_blocks`` of
the same RAM, grid and entity features with ``obs.threat`` on, all zero with it off (the default), and the switch
changes nothing else the env returns. A Goriya's ``lane_wait`` and ``lane_soon`` read its throw timer as the frames
watched know it (schema 11, ``zelda::watch``: the env's own watch), not from the RAM alone: left out of the match."""

import numpy as np

from triforce import _native
from triforce.observation import ENTITY_THREAT_FEATURES, observation_space
from triforce.specialist import load_specialist

from .conftest import REPO_STATES_DIR

ACTIONS = ['SWORD E', 'MOVE E 8', 'MOVE N 8', 'SWORD N', 'MOVE S 8', 'MOVE S 8', 'SWORD S', 'MOVE N 8']


def _play(threat: bool, steps: int = 80):
    config = load_specialist('goriya')
    config = config.replace(obs={**vars(config.obs), 'threat': threat})
    env = _native.Env(config, start_state='7_1bw_0', seed=3, strict_actions=False, states_dir=REPO_STATES_DIR)
    obs, _ = env.reset(seed=3)
    out = []
    for step in range(steps):
        ram = np.frombuffer(env.state.ram, dtype=np.uint8)[:0x800].copy()
        out.append((obs, ram))
        obs, _, terminated, truncated, _ = env.step(ACTIONS[step % len(ACTIONS)])
        if terminated or truncated:
            break
    return out


def test_the_block_is_threat_blocks_with_the_switch_and_zero_without():
    on, off = _play(True), _play(False)
    assert len(on) == len(off) > 20
    space = observation_space()
    carrier = ENTITY_THREAT_FEATURES.index('bomb_carrier')
    watched = [ENTITY_THREAT_FEATURES.index(n) for n in ('lane_wait', 'lane_soon')]
    seen = np.zeros(len(ENTITY_THREAT_FEATURES))
    for (a, ram), (b, _) in zip(on, off):
        for key in a:
            if key != 'entity_threat':
                assert np.array_equal(a[key], b[key]), key
        assert not b['entity_threat'].any()
        want = _native.threat_blocks(ram[None], a['grid'][None].astype(np.uint8), a['entity_features'][None])[0]
        got = a['entity_threat'].copy()
        got[:, carrier] = 0
        goriyas = np.isin(a['entity_types'], (0x05, 0x06))
        for c in watched:
            got[goriyas, c] = want[goriyas, c] = 0
        assert np.array_equal(got, want)
        assert space['entity_threat'].contains(a['entity_threat'])
        assert not a['entity_threat'][a['entity_features'][:, 0] <= 0].any()
        seen = np.maximum(seen, a['entity_threat'].max(axis=0))
    names = list(ENTITY_THREAT_FEATURES)
    assert seen[names.index('soon_stand')] > 0 or seen[names.index('soon_N')] > 0, "a Goriya came near"
    assert seen[names.index('lane_ready')] > 0, "a Goriya could throw"


def test_under_the_clock_nothing_threatens_and_no_lane_is_ready():
    """2.0.3.0 (the owner, Dec 4; ``~/zelda/2.0.3.0-clocks.md`` §1A): the Goriya room's states with ``InvClock``
    ($66C) poked: every present row reads no touch soon (``soon_*`` 0), far (``near_*`` 1) and no lane (``lane_*`` 0),
    where the same states without it had a Goriya ready to throw."""
    names = list(ENTITY_THREAT_FEATURES)
    soon = [names.index(f'soon_{m}') for m in ('stand', 'N', 'S', 'W', 'E')]
    near = [names.index(f'near_{m}') for m in ('stand', 'N', 'S', 'W', 'E')]
    lane = [names.index(n) for n in ('lane_ready', 'lane_wait', 'lane_in', 'lane_soon')]
    ready = 0.0
    for obs, ram in _play(True):
        grid, feats = obs['grid'][None].astype(np.uint8), obs['entity_features'][None]
        ready = max(ready, float(_native.threat_blocks(ram[None], grid, feats)[0][:, lane[0]].max()))
        clocked = ram.copy()
        clocked[0x66C] = 1
        got = _native.threat_blocks(clocked[None], grid, feats)[0]
        present = obs['entity_features'][:, 0] > 0
        assert not got[present][:, soon].any() and (got[present][:, near] == 1).all()
        assert not got[:, lane].any()
    assert ready > 0, "a Goriya could throw without the clock"

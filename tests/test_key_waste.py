"""2.0.4.0 (KeyWaste): `reward.key_waste` (`penalty-key-wasted`, a key spent on a door the route doesn't take) was off
in every d3first task and on in the PPO stage's goriya overlay (arm G, then the union U, the pick). 2.0.5.0 carries it
into the fresh generation: goriya's d3first task prices a wasted key at 1.5, and no other task does. The term is
tested on recorded play in `crates/env/tests/key_waste.rs`."""
from pathlib import Path

from triforce import _native

TASKS = Path(__file__).resolve().parents[1] / 'specialists' / 'd3first'


def test_only_the_goriya_task_prices_a_wasted_key():
    assert 'penalty-key-wasted' in _native.REWARD_TERMS
    for path in sorted(TASKS.glob('*.yaml')):
        if path.name.startswith('_'):
            continue
        reward = _native.SpecialistConfig.load(str(path)).to_dict()['reward']
        if path.stem == 'goriya':
            assert reward['key_waste'] == 1.5
        else:
            assert 'key_waste' not in reward, path.name

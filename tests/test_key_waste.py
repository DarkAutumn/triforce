"""2.0.4.0 (KeyWaste): `reward.key_waste` (`penalty-key-wasted`, a key spent on a door the route doesn't take) is off
in every d3first task: absent from the task JSON, so their task hashes stay and today's networks train on today's
reward. An arm turns it on in its own overlay. The term is tested on recorded play in `crates/env/tests/key_waste.rs`."""
from pathlib import Path

from triforce import _native

TASKS = Path(__file__).resolve().parents[1] / 'specialists' / 'd3first'


def test_no_task_prices_a_wasted_key():
    assert 'penalty-key-wasted' in _native.REWARD_TERMS
    for path in sorted(TASKS.glob('*.yaml')):
        if path.name.startswith('_'):
            continue
        assert 'key_waste' not in _native.SpecialistConfig.load(str(path)).to_dict()['reward'], path.name

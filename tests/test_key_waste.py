"""2.0.4.0 (KeyWaste): `reward.key_waste` (`penalty-key-wasted`, a key spent on a door the route doesn't take) was off
in every d3first task and on in the PPO stage's goriya overlay (arm G, then the union U, the pick) at 1.5. 2.0.5.0
(KeyPrice; the owner, Dec 13: "Key waste should be more") prices it at 5 for the whole generation
(`_generation.yaml`), so every d3first task prices a wasted key at 5. The term is tested on recorded play in
`crates/env/tests/key_waste.rs`."""
from pathlib import Path

from triforce import _native

TASKS = Path(__file__).resolve().parents[1] / 'specialists' / 'd3first'


def test_every_d3first_task_prices_a_wasted_key_at_5():
    assert 'penalty-key-wasted' in _native.REWARD_TERMS
    paths = [p for p in sorted(TASKS.glob('*.yaml')) if not p.name.startswith('_')]
    assert paths
    for path in paths:
        reward = _native.SpecialistConfig.load(str(path)).to_dict()['reward']
        assert reward.get('key_waste') == 5.0, path.name

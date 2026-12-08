"""2.0.4.0 (W2): `reward.orbiter_hit` is the Patra task's alone (`specialists/d3first/patra.yaml`), absent from every
other d3first task's JSON (their task hashes stay), and `reward-orbiter-hit` is a term the metrics know. The term itself
is tested on recorded crossings in `crates/env/tests/orbiters.rs`."""
from pathlib import Path

from triforce import _native

TASKS = Path(__file__).resolve().parents[1] / 'specialists' / 'd3first'


def test_only_the_patra_task_pays_the_orbiter_hit():
    assert 'reward-orbiter-hit' in _native.REWARD_TERMS
    for path in sorted(TASKS.glob('*.yaml')):
        if path.name.startswith('_'):
            continue
        reward = _native.SpecialistConfig.load(str(path)).to_dict()['reward']
        if path.stem == 'patra':
            assert reward['orbiter_hit'] == 0.5
        else:
            assert 'orbiter_hit' not in reward, path.name

"""2.0.4.0 (W2): `reward.orbiter_hit` is the Patra task's alone (`specialists/d3first/patra.yaml`), absent from every
other d3first task's JSON (their task hashes stay), `reward-orbiter-hit` is a term the metrics know, and the env pays
it on 9x16's crossing through the real step pipeline (the look-ahead, the ledger, the route's objective). The term is
tested on recorded crossings in `crates/env/tests/orbiters.rs`."""
from pathlib import Path

from triforce import _native

from .conftest import REPO_STATES_DIR, require_rom

TASKS = Path(__file__).resolve().parents[1] / 'specialists' / 'd3first'
BOMBS = 0x658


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


def test_swords_into_9x16s_ring_pay_the_first_four_hits_of_a_crossing():
    """From 9x16's W door Link steps in and swings east as the ring comes round. With 4 bombs or more the route passes
    Patra (a MOVE objective): the first four children hit pay (0.5 each, halved on a step that also cost health), no
    more. Below 4 the route fights him for his bombs, and the children are targets: nothing extra."""
    require_rom()
    config = _native.SpecialistConfig.load(str(TASKS / 'patra.yaml'))
    env = _native.Env(config, explicit_starts=True, strict_actions=False, seed=0, states_dir=str(REPO_STATES_DIR))
    crossings = paying = fights = 0
    for seed in range(1, 9):
        env.reset(seed=seed, options={'start_state': 'd3first_9_16w_0'})
        crossing = bytes(env.state.ram)[BOMBS] >= 4
        paid = []
        for i in range(40):
            _, _, terminated, truncated, info = env.step('MOVE E 8' if i < 3 else 'SWORD E')
            if 'reward-orbiter-hit' in info['rewards']:
                paid.append(info['rewards']['reward-orbiter-hit'])
            if terminated or truncated:
                break
        if crossing:
            crossings += 1
            paying += bool(paid)
            assert all(value in (0.25, 0.5, 0.75, 1.0) for value in paid), (seed, paid)
            assert len(paid) <= 4 and sum(paid) <= 4 * 0.5, (seed, paid)    # four hits at most
        else:
            fights += 1
            assert not paid, (seed, paid)
    env.close()
    # Seed 1's swings meet no child in its 37; the other crossings' do. How many of the eight resets hold 4 bombs is
    # the draw's (2.0.5.1: four in five from 2.0.5.0's arrivals at this door, 68% of them at 4 or more): both kinds
    # must come up, not a share of them.
    assert crossings >= 2 and paying >= crossings - 1 and fights >= 1, (crossings, paying, fights)

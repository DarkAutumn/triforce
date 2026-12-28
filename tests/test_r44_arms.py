"""2.0.4.0's T4 arms (docs/retrospectives/2.0.4.md "Stage 1"): the others group's members with the stuck-curriculum
rule, and the 7x0d room slot's W-PS arm, each its task as committed with `curriculum.stuck` the one difference."""

from pathlib import Path

import pytest

from triforce.lab.collect import task_yaml
from triforce.specialist import load_specialist

ROOT = Path(__file__).resolve().parents[1]
ARMS = ROOT / 'experiments' / 'r44'
STUCK = {'episodes': 300, 'success': 0.05}


def _without_stuck(path) -> dict:
    task = load_specialist(str(path)).to_dict()
    task['curriculum'].pop('stuck', None)
    return task


@pytest.mark.parametrize('family', ['pols-voice', 'wallmaster', 'lanmola', 'patra'])
def test_the_others_members_stuck_overlays_differ_by_the_rule_alone(family):
    overlay = ARMS / 'stuck' / f'{family}.yaml'
    assert load_specialist(str(overlay)).to_dict()['curriculum']['stuck'] == STUCK
    assert _without_stuck(overlay) == _without_stuck(task_yaml(f'{family}@d3first'))


def test_the_7x0d_slot_arms_differ_by_one_switch_each():
    both = ARMS / 'wallmaster-7x0d-stuck.yaml'                  # W-PS
    phase = ARMS / 'wallmaster-7x0d.yaml'                       # W-P
    stuck = ARMS / 'stuck' / 'wallmaster.yaml'                  # W-S
    curricula = {p.name: load_specialist(str(p)).to_dict()['curriculum'] for p in (both, phase, stuck)}
    # 0.3 over flush and clear until 2.1.0.0's second student; 0.45 with the starts under the clock beside them.
    assert curricula[both.name]['stuck'] == STUCK and curricula[both.name]['phase_starts'] == 0.45
    assert curricula[phase.name].get('stuck') is None and curricula[phase.name]['phase_starts'] == 0.45
    assert curricula[stuck.name]['stuck'] == STUCK and not curricula[stuck.name].get('phase_starts')
    assert _without_stuck(both) == _without_stuck(phase)

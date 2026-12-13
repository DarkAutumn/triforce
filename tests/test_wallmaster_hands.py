"""2.0.4.0 T1: an evaluation visit's Wallmaster hands and fires (``crates/zelda/src/hands.rs``, the visit's
``hand_*``), in the emulator from 7x0d's walked door state."""

import json

from triforce import _native
from triforce.lab.collect import task_yaml
from triforce.specialist import load_specialist

from .conftest import REPO_STATES_DIR, require_state

DOOR = 'd3first_7_0dw_0'
PLAY = ['WAIT 16', 'CANDLE S', 'WAIT 16', 'WAIT 16', 'WAIT 16', 'WAIT 16', 'MOVE N 4', 'CANDLE N']


def test_hands_come_from_the_wall_link_stands_at_and_the_side_he_faces():
    """Link at the door's spot ($20, $8D) stands flush with the W wall (asm:Wallmaster_Update): the first hand comes
    out of it at once, and with Link facing E (not up) on the down side (asm:Wallmaster_CalcStartPosition), so it
    comes up the wall at him from the S. The fire laid S lies on its way and kills it (2.0.3.0's line): a fire toward
    a near hand on its side. Stepped up the wall facing N (the decreasing way: `Steps_OtherWay`), the next hand of the
    W wall comes down at him from the N, out on the step the fire N is made: a fire toward it too (a hand that comes
    out inside the step counts with the step). The episode ends at its step limit (the visit's exit `timeout`)."""
    require_state(DOOR)
    fields = load_specialist(task_yaml('wallmaster@d3first')).to_dict()
    fields['max_steps'] = len(PLAY)
    env = _native.Env(_native.SpecialistConfig.from_json(json.dumps(fields)), start_state=DOOR,
                      states_dir=str(REPO_STATES_DIR), track_visits=True, strict_actions=False)
    env.reset(seed=0)
    for action in PLAY:
        _, _, terminated, truncated, info = env.step(action)
    assert truncated and not terminated and info['ending'] == 'max-steps'
    (visit,) = env.take_visits()
    assert (visit['level'], visit['room'], visit['exit']) == (7, 0x0D, 'timeout')
    hands = {k[len('hand_'):]: v for k, v in visit.items() if k.startswith('hand_')}
    assert len(hands) == 22
    assert {k: v for k, v in hands.items() if v} == {
        'out_w': 2, 'from_s': 1, 'from_n': 1, 'killed_w': 1, 'fires_s': 1, 'fires_n': 1,
        'fires_hand_out': 2, 'fires_hand_near': 2, 'toward_s': 1, 'toward_n': 1}

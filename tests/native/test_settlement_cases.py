"""The look-ahead's settlement on Audit79's cases (`~/zelda/2.0.3.0-settlement-audit.md`, checks 4 and 6): 2.0.2.0's
own play, cut from its replays at the BOMB decision (``tests/fixtures/settlement``: the machine there, and the
decisions after it with the frame each began on and the next one's), stepped again through the specialist's Env.

- Manhandla (3x4d): a hand that dies while another lives turns into the dead dummy (`$5D`) on its death frame
  (asm:Manhandla_CheckCollisions@MakeDeadDummy); that death is the blast's. A bomb pays 0.75 a hand its blast kills,
  and nothing is taken back (until Audit79, Dec 5, only the last hand was credited, and a credited hand that died as
  a dummy was taken back as "killed first").
- The room-exit step (3x5b): a blast that kills inside the step leaving the room lands; nothing is taken back.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

native = pytest.importorskip('triforce._native')

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / 'tests' / 'fixtures' / 'settlement'
CASES = {case['name']: case for case in json.loads((FIXTURES / 'cases.json').read_text(encoding='utf-8'))}


def play(name):
    """Steps the case's decisions from its BOMB on; every step must end on the replay's next decision frame, and only
    the last may end the episode (the room-exit case leaves the room). Returns the reward terms summed over them."""
    case = CASES[name]
    env = native.Env(str(REPO / 'specialists' / 'd3first' / f"{case['family']}.yaml"), strict_actions=False)
    env.set_route(case['route'], case['route_step'])
    env.restore(native.Snapshot.from_state_file((FIXTURES / f'{name}.tfzstate').read_bytes()), 'visit')
    totals = Counter()
    for k, (label, frame, following) in enumerate(case['steps']):
        _, _, terminated, truncated, info = env.step(label)
        assert frame + info['frames'] + info['menu_frames'] == following, f"{name}: {label} at {frame}"
        totals.update(info['rewards'])
        assert k == len(case['steps']) - 1 or not (terminated or truncated), f"{name}: ended at {frame}"
    return totals


@pytest.mark.parametrize('name, hands', [
    ('manhandla-3-hands', 3),       # route-po seed 5, visit 2: BOMB at 10008, hands 1, 2 and 4 die at 10057
    ('manhandla-4-hands', 4),       # route-po seed 6, visit 2: BOMB at 10111
    ('manhandla-dummy-hand', 4),    # route-po seed 789, visit 2: BOMB at 13611, hand 1 dies as a dummy at 13667
])
def test_a_bomb_pays_every_hand_its_blast_kills(name, hands):
    totals = play(name)
    assert totals['reward-manhandla-hand'] == pytest.approx(0.75 * hands)
    for term in ('penalty-unlanded-credit', 'penalty-bomb-spoiled', 'reward-boss-hit'):
        assert term not in totals, (term, totals[term])


def test_a_blast_inside_the_room_exit_step_lands():
    """d3 seed 787, visit 0 (3x5b): BOMB at 1525; the MOVE N from 1558 leaves the room, and its blast kills the
    Darknut at 1575 inside it: the kill's armed drop is paid, the bomb's credit kept."""
    totals = play('darknut-room-exit')
    assert totals['reward-bomb-hit'] == pytest.approx(0.5)
    assert totals['reward-armed-bomb-drop'] == pytest.approx(0.75)
    assert 'penalty-unlanded-credit' not in totals

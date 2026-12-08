"""The look-ahead's settlement on Audit79's cases (`~/zelda/2.0.3.0-settlement-audit.md`, checks 4 and 6) and the
splits Fix80 found paid (Fix81): 2.0.2.0's own play, cut from its replays at the weapon's decision
(``tests/fixtures/settlement``: the machine there, and the decisions after it with the frame each began on and the next
one's), stepped again through the specialist's Env.

- Manhandla (3x4d): a hand that dies while another lives turns into the dead dummy (`$5D`) on its death frame
  (asm:Manhandla_CheckCollisions@MakeDeadDummy); that death is the blast's. A bomb pays 0.75 a hand its blast kills,
  and nothing is taken back (until Audit79, Dec 5, only the last hand was credited, and a credited hand that died as
  a dummy was taken back as "killed first").
- The room-exit step (3x5b): a blast that kills inside the step leaving the room lands; nothing is taken back.
- The split (4x31, 4x32; the owner, Dec 5): a Vire's split into its Red Keese, a Zol's into its Gels, pays nothing on
  the MOVE that sees it (until then its leftover HP paid `reward-hit` there); the hit that split it pays `reward-hit`,
  a sword shot's too (`env::critic::SPLIT_CHILD_REWARD`: one price however it dies).
"""

import json
from collections import Counter
from pathlib import Path

import pytest

native = pytest.importorskip('triforce._native')

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / 'tests' / 'fixtures' / 'settlement'
CASES = {case['name']: case for case in json.loads((FIXTURES / 'cases.json').read_text(encoding='utf-8'))}


def steps(name):
    """Steps the case's decisions from its weapon on; every step must end on the replay's next decision frame, and only
    the last may end the episode (the room-exit case leaves the room). Returns each step's reward terms."""
    case = CASES[name]
    env = native.Env(str(REPO / 'specialists' / 'd3first' / f"{case['family']}.yaml"), strict_actions=False)
    env.set_route(case['route'], case['route_step'])
    env.restore(native.Snapshot.from_state_file((FIXTURES / f'{name}.tfzstate').read_bytes()), 'visit')
    rewards = []
    for k, (label, frame, following) in enumerate(case['steps']):
        _, _, terminated, truncated, info = env.step(label)
        assert frame + info['frames'] + info['menu_frames'] == following, f"{name}: {label} at {frame}"
        rewards.append(info['rewards'])
        assert k == len(case['steps']) - 1 or not (terminated or truncated), f"{name}: ended at {frame}"
    return rewards


def play(name):
    """The case's reward terms summed over its steps."""
    totals = Counter()
    for rewards in steps(name):
        totals.update(rewards)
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


COMBAT = ('reward-hit', 'reward-beam-hit', 'reward-beam-distance', 'reward-boss-hit', 'reward-split-child')


@pytest.mark.parametrize('name', [
    'vire-beam-split',  # d4 seed 16, 4x31 visit 0: BEAMS E at 2299, lands at 2340; the MOVE E from 2340 sees the split
    'zol-sword-split',  # d4 seed 16, 4x32 visit 1: SWORD E at 3201 hits the Zol; the MOVE S 32 from 3225 sees the split
])
def test_the_split_pays_nothing_and_its_hit_pays_once(name):
    rewards = steps(name)
    assert not any(term in rewards[-1] for term in COMBAT), rewards[-1]     # 2.0.2.0 paid reward-hit 0.25 here
    paid = Counter()
    for r in rewards:
        paid.update({term: v for term, v in r.items() if term in COMBAT})
    assert paid == {'reward-hit': pytest.approx(0.25)}, paid               # the beam's 0.55 was beam-hit and distance

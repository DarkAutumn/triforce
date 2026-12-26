"""2.0.4.0 (TrapRoom, the lead's fix 1 and `cap: 1`): in a task that prices hearts, a failure ending other than a death
pays `penalty-heart-value-quit`, the killing blow's capped heart term (`env::rewards::score_step`), and the d3first
tasks cap that blow at 1. With the cap at 20 and no quit charge the rooms teacher gen4-rooms/s1 stood in 4:0x02's W
doorway until `stuck` and walked back out of 3:0x4c (a death cost about 40; giving up the terminal 20 alone). From
both doors' walk states, at full hearts: a death in random play into the traps returns about what walking back out
does (2.0.3.0's balance), and a stall's last step pays the same failure as the wrong exit (its return is that failure
50 steps later). A bootstrapped truncation pays nothing and a task that doesn't price hearts pays what it did. The
term itself is tested in `crates/env/tests/critic.rs`."""
import json
import random
from pathlib import Path

import pytest

from triforce import _native
from triforce.actions import Action, ActionKind, ActionMask, KINDS, durations

from .conftest import REPO_STATES_DIR, require_state

TASK = Path(__file__).resolve().parents[1] / 'specialists' / 'd3first' / 'trap-room.yaml'
QUIT = 'penalty-heart-value-quit'
GAMMA = 0.99
# door: (entry side, a wait toward the room, the walk back out)
DOORS = {'4_02w': ('W', 'WAIT E 16', 'MOVE W 16'), '3_4cs': ('S', 'WAIT N 16', 'MOVE S 16')}


def _env(**changes):
    fields = json.loads(json.dumps(_native.SpecialistConfig.load(str(TASK)).to_dict()))
    fields['ram_randomization'] = {'hp': ['max', 'max']}
    fields.update(harvested_fraction=0.0, harvested_states=None)
    for key, value in changes.items():
        if key == 'heart_value':
            fields['reward']['heart_value'].update(value)
        else:
            fields[key] = value
    config = _native.SpecialistConfig.from_json(json.dumps(fields))
    return _native.Env(config, explicit_starts=True, strict_actions=True, states_dir=str(REPO_STATES_DIR))


def _play(env, door, seed, choose):
    """(discounted return, ending, the last step's reward terms) of one episode from the door's walk state."""
    env.reset(seed=seed, options={'start_state': f'd3first_{door}_0'})
    rng = random.Random(seed)
    ret, g = 0.0, 1.0
    for _ in range(700):
        _, r, terminated, truncated, info = env.step(choose(ActionMask.from_flat(env.mask), rng))
        ret += g * r
        g *= GAMMA
        if terminated or truncated:
            return ret, info.get('ending'), info.get('rewards') or {}, truncated
    raise AssertionError('no ending in 700 steps')


def _random_in(entry):
    """A uniform legal action, never the MOVE back out the entry side while another MOVE is offered."""
    def choose(mask, rng):
        choices = []
        for kind in KINDS:
            if not mask.kind[kind]:
                continue
            for d in mask.directions(kind) or [None]:
                if kind == ActionKind.MOVE and d is not None and d.name == entry and len(mask.directions(kind)) > 1:
                    continue
                timed = kind in (ActionKind.MOVE, ActionKind.WAIT)
                for u in durations(kind) if timed else [None]:
                    text = ' '.join(x for x in (kind.name, d.name if d is not None else None,
                                                str(u) if u is not None else None) if x)
                    if mask.is_allowed(Action.parse(text)):
                        choices.append(text)
        return rng.choice(choices)
    return choose


@pytest.mark.parametrize('door', sorted(DOORS))
def test_giving_up_costs_what_dying_trying_does(door):
    require_state(f'd3first_{door}_0')
    entry, wait, leave = DOORS[door]
    env = _env()
    wrong, ending, last, _ = _play(env, door, 0, lambda mask, rng: leave)
    assert ending == 'exit-wrong'
    assert last[QUIT] == pytest.approx(-1.0), last           # full hearts: the blow's price, at the tasks' cap 1
    played = [_play(env, door, seed, _random_in(entry)) for seed in range(10)]
    deaths = [(r, t) for r, e, t, _ in played if e == 'death']
    assert len(deaths) >= 7, [e for _, e, _, _ in played]
    assert all(QUIT not in t for _, t in deaths), deaths
    death = sum(r for r, _ in deaths) / len(deaths)
    # Within a few points: the deaths come 20-45 steps in, discounted (2.0.4.0's potential 57 at cap 1: death −23.9,
    # wrong exit −20.8 at 4:0x02; 2.0.3.0's code: −22.5 and −19.9; cap 20: −37 and −39.6). 2.0.5.0's rule (potential
    # 20, the floor 0.6 a heart) keeps them so.
    assert abs(death - wrong) < 6.0, (death, wrong)
    stall, ending, last, _ = _play(env, door, 0, lambda mask, rng: wait)
    assert ending == 'stuck'
    assert last[QUIT] == pytest.approx(-1.0) and last['penalty-terminal-failure'] == pytest.approx(-20.0), last
    # The stall's return is the same failure 50 steps later (and its walking shaping): 21 × 0.99^49 ≈ 12.9.
    assert stall == pytest.approx(-21.0 * GAMMA ** 49, abs=2.0), stall


def test_a_truncation_pays_no_quit_and_an_unpriced_task_pays_what_it_did():
    require_state('d3first_4_02w_0')
    # max-steps truncates (bootstrapped) once the task names it no failure.
    env = _env(endings={'no-damage': 'hard-failure', 'drops-left': 'soft-failure'}, max_steps=3)
    _, ending, last, truncated = _play(env, '4_02w', 0, lambda mask, rng: 'WAIT E 16')
    assert (ending, truncated) == ('max-steps', True)
    assert QUIT not in last and 'penalty-terminal-failure' not in last, last
    # No heart price: the wrong exit costs the terminal 20 and its own terms, no quit.
    env = _env(heart_value={'potential': 0.0, 'cap': 0.0, 'min_per_heart': 0.0})
    wrong, ending, last, _ = _play(env, '4_02w', 0, lambda mask, rng: 'MOVE W 16')
    assert ending == 'exit-wrong' and QUIT not in last, last
    assert wrong == pytest.approx(-19.85, abs=0.2), wrong

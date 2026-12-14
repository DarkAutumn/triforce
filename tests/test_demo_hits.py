"""`scripts/demo_hits.py`: a demonstration row inside a hit, and the clock's timer that is none."""

import importlib.util
from pathlib import Path

import numpy as np

from triforce import _native

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'demo_hits.py'


def _module():
    spec = importlib.util.spec_from_file_location('demo_hits', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(timer, clock):
    n = len(timer)
    link = np.zeros((n, len(_native.LINK_FEATURES)), np.float32)
    history = np.ones((n, len(_native.HISTORY_FEATURES)), np.float32)    # no episode's first row
    history[:, list(_native.HISTORY_FEATURES).index('interrupt_damage')] = 0
    room = np.zeros((n, len(_native.ROOM_STATE_FEATURES)), np.float32)
    link[:, list(_native.LINK_FEATURES).index('invincibility')] = timer
    room[:, list(_native.ROOM_STATE_FEATURES).index('clock_active')] = clock
    return {'obs/link': link, 'obs/history': history, 'obs/room_state': room}


def test_a_hit_is_found_and_the_clocks_timer_is_not():
    """A rise to 0.75 that falls is a hit with the clock off; the same timer with the clock running (asm:InvClock: the
    game adds $10 every frame, SecondFactor, Dec 14) is none, and its rows are counted apart."""
    demo_hits = _module()
    timer = [0.0, 0.0, 0.59, 0.5, 0.4, 0.0]
    inv, dmg, clocked = demo_hits.hit_rows(_rows(timer, [0] * 6))
    assert inv.tolist() == [2] and dmg.tolist() == [] and clocked == 0
    inv, _, clocked = demo_hits.hit_rows(_rows(timer, [0, 1, 1, 1, 1, 0]))
    assert inv.tolist() == [] and clocked == 5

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


def test_a_bubbles_touch_is_no_hit_under_the_visit_indexs_rule(tmp_path):
    """`--bubbles`: a timer rise whose row shows the sword block switched on, or SwordBlockedLongTimer ($4C, one down
    every 10 frames) above what the decision's frames let it fall to (a touch while the sword was already blocked sets
    it back to $10), is counted apart, no hit; a rise with the block running down as it should stays a hit."""
    demo_hits = _module()
    z = _rows([0.0, 0.59, 0.5, 0.0, 0.59, 0.5], [0] * 6)
    link, history = z['obs/link'], z['obs/history']
    history[:, list(_native.HISTORY_FEATURES).index('frames')] = 8 / 64          # 8 frames: $4C falls by 0 or 1
    link[1:, list(_native.LINK_FEATURES).index('sword_blocked')] = 1
    link[1:, list(_native.LINK_FEATURES).index('sword_blocked_time')] = [16, 15, 14, 14, 13]
    link[:, list(_native.LINK_FEATURES).index('sword_blocked_time')] /= 16
    assert demo_hits.hit_rows(z)[0].tolist() == [1, 4]
    assert demo_hits.bubble_rows(z).tolist() == [1]
    path = tmp_path / 'rows.npz'
    np.savez(path, **z)
    assert demo_hits.main([str(path)]) == 1
    assert demo_hits.main(['--bubbles', str(path)]) == 1          # row 4: the block running down, a hit
    # Row 4's decision ran 40 frames: $4C at 13, not 10 or less, was set back to $10 by a touch.
    history[4, list(_native.HISTORY_FEATURES).index('frames')] = 40 / 64
    np.savez(path, **z)
    assert demo_hits.bubble_rows(z).tolist() == [1, 4]
    assert demo_hits.main(['--bubbles', str(path)]) == 0

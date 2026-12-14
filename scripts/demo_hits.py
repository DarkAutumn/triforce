"""Rows of demonstration files inside a hit (Data205, 2.0.5.0 P6/#129: a hit and a heart picked up in one decision,
which a net health check misses). Every row's observation shows the decision before it: `history.interrupt_damage`
(the last action ended on a hit) and `link.invincibility` (Link's ObjInvincibilityTimer, set to 24 on a hit and
running down for about 48 frames, so any hit in a decision shorter than that leaves it above 0 at the next row).

A hit is a rise of the timer to 24 (0.75 here) or less that then falls, at a row whose clock is off. With the clock
taken (`room_state.clock_active`, asm:InvClock) the game adds $10 to the timer every frame
(asm:Mode5Play_UpdateWorld; SecondFactor, Dec 14) and Link cannot be hit, so those rows are no hit; they are counted
apart. A row inside 3:0x59's long stretches at 32 or more is no hit either (it never falls from a rise to 0.75 or less).

    python scripts/demo_hits.py FILE.npz...          (exit 1 when a row is inside a hit)
"""
import sys

import numpy as np

from triforce import _native

INV = list(_native.LINK_FEATURES).index('invincibility')
DMG = list(_native.HISTORY_FEATURES).index('interrupt_damage')
CLOCK = list(_native.ROOM_STATE_FEATURES).index('clock_active')


def hit_rows(z) -> tuple[np.ndarray, np.ndarray, int]:
    """(rows whose timer shows a hit, rows whose last action ended on one, rows with the clock running)."""
    link, hist, room = z['obs/link'], z['obs/history'], z['obs/room_state']
    x = link[:, INV]
    clock = room[:, CLOCK] > 0
    # The row before (none at an episode's first row, `history` all zero there), and the clock on either side of it.
    first = hist[:, 0] == 0
    prev = np.where(first, 0.0, np.concatenate([[0.0], x[:-1]]))
    clock_prev = np.where(first, False, np.concatenate([[False], clock[:-1]]))
    nxt = np.concatenate([x[1:], [0.0]])
    clocked = clock | clock_prev
    inv = (x > prev) & (x <= 0.75) & (nxt <= x) & ~clocked
    dmg = hist[:, DMG] > 0
    return np.flatnonzero(inv), np.flatnonzero(dmg), int(clocked.sum())


def main(argv=None) -> int:
    bad = 0
    for path in (argv if argv is not None else sys.argv[1:]):
        z = np.load(path)
        inv, dmg, clocked = hit_rows(z)
        rows = np.union1d(inv, dmg)
        bad += len(rows)
        print(f"{path.split('/')[-1]:34} rows {len(z['obs/link']):6}  invincible {len(inv):4}  damage-interrupt "
              f"{len(dmg):4}  clock rows {clocked:5}  first rows {rows[:8].tolist()}")
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())

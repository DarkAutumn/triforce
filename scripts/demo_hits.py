"""Rows of demonstration files inside a hit (Data205, 2.0.5.0 P6/#129: a hit and a heart picked up in one decision,
which a net health check misses). Every row's observation shows the decision before it: `history.interrupt_damage`
(the last action ended on a hit) and `link.invincibility` (Link's ObjInvincibilityTimer, set to 24 on a hit and
running down for about 48 frames, so any hit in a decision shorter than that leaves it above 0 at the next row).

A hit is a rise of the timer to 24 (0.75 here) or less that then falls, at a row whose clock is off. With the clock
taken (`room_state.clock_active`, asm:InvClock) the game adds $10 to the timer every frame
(asm:Mode5Play_UpdateWorld; SecondFactor, Dec 14) and Link cannot be hit, so those rows are no hit; they are counted
apart. A row inside 3:0x59's long stretches at 32 or more is no hit either (it never falls from a rise to 0.75 or less).

`--bubbles`: the visit index's damage rule (`triforce.visit_index`, the owner, Dec 14: "a Bubble's touch is not
damage"). A Bubble's touch raises the timer as a hit does, and blocks the sword: `link.sword_blocked` goes on and
SwordBlockedLongTimer ($4C, `link.sword_blocked_time` × 16) is set to $10, then falls one every 10 frames. A row whose
timer rise or damage interrupt comes with the block switched on, or with $4C higher than the decision's frames
(`history.frames` × 64, a lower bound once that is capped) let it fall to from the row before (a touch while the sword
was already blocked: it sets $4C back to $10), is the touch, counted apart (`bubble`), no hit. A hit taken in the same
decision as a touch is excused with it (the index tells them apart by frame, within 2 frames).

    python scripts/demo_hits.py [--bubbles] FILE.npz...          (exit 1 when a row is inside a hit)
"""
import argparse
import sys

import numpy as np

from triforce import _native

INV = list(_native.LINK_FEATURES).index('invincibility')
BLOCKED = list(_native.LINK_FEATURES).index('sword_blocked')
BLOCKED_TIME = list(_native.LINK_FEATURES).index('sword_blocked_time')
FRAMES = list(_native.HISTORY_FEATURES).index('frames')
BLOCK_TICK, BLOCK_SCALE, FRAMES_SCALE = 10, 16, 64   # $4C falls one every 10 frames; obs / 16; history frames / 64
DMG = list(_native.HISTORY_FEATURES).index('interrupt_damage')
CLOCK = list(_native.ROOM_STATE_FEATURES).index('clock_active')


def _before(values: np.ndarray, first: np.ndarray, empty=0.0) -> np.ndarray:
    """Each row's value at the row before (`empty` at an episode's first row, `history` all zero there)."""
    return np.where(first, empty, np.concatenate([[empty], values[:-1]]))


def hit_rows(z) -> tuple[np.ndarray, np.ndarray, int]:
    """(rows whose timer shows a hit, rows whose last action ended on one, rows with the clock running)."""
    link, hist, room = z['obs/link'], z['obs/history'], z['obs/room_state']
    x = link[:, INV]
    clock = room[:, CLOCK] > 0
    first = hist[:, 0] == 0
    prev = _before(x, first)
    clock_prev = _before(clock, first, False)
    nxt = np.concatenate([x[1:], [0.0]])
    clocked = clock | clock_prev
    inv = (x > prev) & (x <= 0.75) & (nxt <= x) & ~clocked
    dmg = hist[:, DMG] > 0
    return np.flatnonzero(inv), np.flatnonzero(dmg), int(clocked.sum())


def bubble_rows(z) -> np.ndarray:
    """Rows whose decision before held a Bubble's touch: the block switched on, or $4C left higher than the
    decision's frames let it fall to (it was set back to $10)."""
    link, hist = z['obs/link'], z['obs/history']
    first = hist[:, 0] == 0
    on = link[:, BLOCKED] > _before(link[:, BLOCKED], first)
    timer = np.rint(link[:, BLOCKED_TIME] * BLOCK_SCALE)
    before = np.rint(_before(link[:, BLOCKED_TIME], first) * BLOCK_SCALE)
    ticks = np.floor(np.rint(hist[:, FRAMES] * FRAMES_SCALE) / BLOCK_TICK)
    raised = ~first & (timer > np.maximum(before - ticks, 0))
    return np.flatnonzero(on | raised)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('files', nargs='+', metavar='FILE.npz')
    parser.add_argument('--bubbles', action='store_true',
                        help="the visit index's rule: a Bubble's touch is no hit (its rows counted apart)")
    args = parser.parse_args(argv)
    bad = 0
    for path in args.files:
        z = np.load(path)
        inv, dmg, clocked = hit_rows(z)
        rows = np.union1d(inv, dmg)
        bubble = np.intersect1d(rows, bubble_rows(z)) if args.bubbles else np.zeros(0, int)
        rows = np.setdiff1d(rows, bubble)
        bad += len(rows)
        print(f"{str(path).split('/')[-1]:34} rows {len(z['obs/link']):6}  invincible {len(inv):4}  damage-interrupt "
              f"{len(dmg):4}  clock rows {clocked:5}" + (f"  bubble {len(bubble):4}" if args.bubbles else '')
              + f"  first rows {rows[:8].tolist()}")
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())

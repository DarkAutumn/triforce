"""Observation schema 11's chase target, ``flip_time``, ``timer_turn`` and Gohma's closed-eye ``phase_time``
(docs/observation-2.0.2.0.md §5-6) against recorded play, as the Goriya columns are in ``test_obs_shooter.py``: a
``_native.Watch`` fed every frame of the golden replays with the room's tiles, as the engine's machine feeds its own,
its belief and columns against what the game did next. Calibration: the chance of each column against how often it
came true, bucket by bucket."""

import functools
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from triforce import _native
from triforce.observation import ENTITY_CHASE_FEATURES

from .conftest import REPO_STATES_DIR

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / 'corpus' / 'replays' / 'golden-d3first-51-networks.tfreplay'
GOLDEN_D2 = ROOT / 'corpus' / 'replays' / 'golden-d2first-34-networks.tfreplay'
TIMER_TURN = list(ENTITY_CHASE_FEATURES).index('timer_turn')
PLAY_MODES = (0x05, 0x09, 0x0A, 0x0B, 0x0C)
FLAG, GAME_MODE, UPDATING, PAUSE, SUBMENU, FLUTE, BRIGHTENING = 0x60, 0x12, 0x11, 0xE0, 0xE1, 0x3C, 0x51E


def _world(ram) -> bool:
    """The play update ran its world on the frame that left ``ram`` (as the watch reads it, at the frame's end)."""
    return bool(ram[GAME_MODE] in PLAY_MODES and ram[UPDATING] and not ram[PAUSE] and not ram[SUBMENU]
                and not ram[FLUTE] and not ram[BRIGHTENING])


@functools.lru_cache(maxsize=None)
def _play(path: Path) -> dict:
    """Every frame of ``path`` through a watch: the belief's chance of flag 1 against the flag, its expected frames to
    the next flip, and every 8th frame each wanderer's ``timer_turn`` against its turn timer (`chase_probe`)."""
    player = _native.ReplayPlayer(path.read_bytes())
    watch = _native.Watch()
    flag, world, other, flip = [], [], [], []
    turn = defaultdict(lambda: [0, 0.0, 0])
    while player.frame < player.frames:
        player.step(1, False)
        image = np.asarray(player.ram(), dtype=np.uint8).copy()
        watch.frame(image[None])
        ram = image[:0x800]
        belief = watch.belief_probe(ram[None])[0]
        flag.append(int(ram[FLAG] != 0))
        world.append(_world(ram))
        other.append(float(belief[0]))
        flip.append(float(belief[1]))
        if world[-1] and len(flag) % 8 == 0:
            _, per = _native.chase_blocks(ram[None], watch)
            probe = _native.chase_probe(ram[None])[0]
            for s in range(11):
                if probe[s][0] == 1 and per[0][s][0] == 1:
                    p = float(per[0][s][TIMER_TURN])
                    b = turn[min(int(p * 10), 9)]
                    b[0], b[1], b[2] = b[0] + 1, b[1] + p, b[2] + int(probe[s][8] != 0)
    return {'flag': np.array(flag), 'world': np.array(world), 'other': np.array(other), 'flip': np.array(flip),
            'turn': dict(turn)}


def _buckets(p, truth):
    """(count, mean chance, how often true) of the chances in each tenth."""
    out = {}
    for k in range(10):
        hit = np.minimum((p * 10).astype(int), 9) == k
        if hit.any():
            out[k] = (int(hit.sum()), float(p[hit].mean()), float(truth[hit].mean()))
    return out


@pytest.mark.parametrize('path', [GOLDEN, GOLDEN_D2], ids=['d3first', 'd2first'])
def test_the_belief_over_the_chase_flag_is_calibrated(path):
    out = _play(path)
    world = out['world']
    other, flag = out['other'][world], out['flag'][world]
    for k, (n, mean, true) in _buckets(other, flag).items():
        if n >= 1000:
            assert abs(mean - true) < 0.08, f"bucket {k}: {n} frames said {mean:.3f}, the flag was 1 on {true:.3f}"
    # It moves off even odds where the monsters show the target, and is rarely sure and wrong.
    assert ((other < 0.3) | (other > 0.7)).mean() > 0.05
    wrong = ((other > 0.99) & (flag == 0)) | ((other < 0.01) & (flag == 1))
    assert wrong.mean() < 0.002, f"{wrong.sum()} of {len(flag)} frames sure and wrong"


@pytest.mark.parametrize('path', [GOLDEN, GOLDEN_D2], ids=['d3first', 'd2first'])
def test_flip_time_is_the_frames_to_the_next_flip_on_average(path):
    out = _play(path)
    flag, world = out['flag'], out['world']
    toggles = np.flatnonzero(flag[1:] != flag[:-1]) + 1
    nxt = np.searchsorted(toggles, np.arange(len(flag)), side='right')
    broken = np.cumsum(~world)
    pred, real = [], []
    for f in np.flatnonzero(world):
        # Only waits the world ran through (a scroll or the flute stops the flips, not the ticks).
        if nxt[f] < len(toggles) and broken[toggles[nxt[f]]] == broken[f]:
            pred.append(out['flip'][f])
            real.append(toggles[nxt[f]] - f)
    pred, real = np.array(pred), np.array(real)
    assert len(pred) > 50000
    assert abs(pred.mean() - real.mean()) < 0.1 * real.mean(), (pred.mean(), real.mean())
    for lo in (10, 20, 30):
        hit = (pred >= lo) & (pred < lo + 10)
        if hit.sum() >= 1000:
            assert abs(pred[hit].mean() - real[hit].mean()) < 0.15 * real[hit].mean(), (lo, pred[hit].mean(),
                                                                                      real[hit].mean())


# `timer_turn` reads lower than the turn timer's truth early after a turn (golden replays: 0.07 against 0.13, 0.14
# against 0.22; docs/observation-2.0.2.0.md §6): a bound on that, not a claim of exactness.
TURN_SLACK = 0.12


@pytest.mark.parametrize('path', [GOLDEN, GOLDEN_D2], ids=['d3first', 'd2first'])
def test_timer_turn_is_calibrated(path):
    for k, (n, total, true) in sorted(_play(path)['turn'].items()):
        if n >= 1000:
            mean, freq = total / n, true / n
            assert abs(mean - freq) < TURN_SLACK, f"bucket {k}: {n} said {mean:.3f}, the timer was out on {freq:.3f}"


def test_gohmas_next_opening_is_the_expectation_over_its_reloads():
    """Gohma left alive in its room (6x1C), Link standing with his hearts kept full: its openings come 384-510
    frames apart (``$C0 OR Random,X`` every second frame, asm:Gohma_Update@DecNextOpenEyeCounter) and the watch's
    expected wait to the next one, from the last it saw, matches the waits on average."""
    game = _native.Game(seed=1, states_dir=REPO_STATES_DIR)
    game.load('6_1cs_0')
    watch = _native.Watch()
    eye, since = [], []
    for f in range(12000):
        if f % 16 == 0:
            game.write(0x66F, 0xFF)
            game.write(0x670, 0xFF)
        state = game.press(0, 1)
        image = np.frombuffer(state.ram, dtype=np.uint8).copy()
        watch.frame(image[None])
        slots = watch.slot_probe()
        gohma = [s for s in range(1, 12) if image[0x34F + s] in (0x33, 0x34)]
        assert gohma, "Gohma lives"
        eye.append(int(image[0x444 + gohma[0]]))
        since.append(float(slots[gohma[0] - 1][5]))
    eye, since = np.array(eye), np.array(since)
    opens = np.flatnonzero(eye[1:] > eye[:-1]) + 1
    gaps = np.diff(opens)
    assert len(opens) > 20 and gaps.min() >= 384 and gaps.max() <= 510, gaps
    nxt = np.searchsorted(opens, np.arange(len(eye)), side='right')
    pred, real = [], []
    for f in range(len(eye)):
        if eye[f] == 0 and since[f] >= 0 and 0 < nxt[f] < len(opens):
            left = [2 * r - since[f] for r in range(0xC0, 0x100) if 2 * r > since[f]]
            pred.append(sum(left) / len(left) if left else 0.0)
            real.append(opens[nxt[f]] - f)
    pred, real = np.array(pred), np.array(real)
    assert abs(pred.mean() - real.mean()) < 0.1 * real.mean(), (pred.mean(), real.mean())

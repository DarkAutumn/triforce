"""r59's look-ahead teachers (``scripts/experiments/r59_ow_hits.py``): what counts as a hit in one decision."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'experiments' / 'r59_ow_hits.py'


@pytest.fixture(scope='module')
def r59():
    spec = importlib.util.spec_from_file_location('r59_ow_hits', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ram(r59, hearts: int, timer: int, clock: int) -> bytes:
    data = bytearray(0x800)
    data[0x66F], data[0x670] = 0xD0 | hearts, 0xFF                     # asm:HeartValues, HeartPartial: full hearts
    data[r59.LINK_INVINCIBLE], data[r59.INV_CLOCK] = timer, clock
    return bytes(data)


def test_a_hit_hidden_by_a_heart_is_a_hit_and_the_clocks_timer_is_not(r59):
    """Data205: a hit and a heart picked up in one decision leave health level, and the timer's rise shows the hit.
    SecondFactor (Dec 14): with the clock taken (`InvClock`) the game adds $10 to the timer every frame
    (asm:Mode5Play_UpdateWorld), so the rise is a hit only with no clock; a fall of health always is."""
    assert r59.hurt(ram(r59, 6, 0, 0), ram(r59, 6, 19, 0))
    assert not r59.hurt(ram(r59, 6, 0x10, 1), ram(r59, 6, 0x90, 1))
    assert not r59.hurt(ram(r59, 6, 0, 0), ram(r59, 6, 0x40, 1))        # the clock taken within the decision
    assert r59.hurt(ram(r59, 6, 0x10, 1), ram(r59, 5, 0x90, 1))
    assert not r59.hurt(ram(r59, 6, 0, 0), ram(r59, 6, 0, 0))

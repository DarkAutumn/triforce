"""``triforce.actions`` is the native action schema (F145): kinds, directions, durations and which heads apply to
which kind come from ``_native``, so a change on the Rust side can't leave the Python copy silently out of step."""

from pathlib import Path

import pytest

from triforce import _native, registry
from triforce.actions import (DIAGONAL_KINDS, DIRECTIONAL_KINDS, DIRECTIONS, DURATIONS, JOINT_SIZE, KINDS,
                              MASK_SIZE, TIMED_KINDS, WAIT_DURATIONS, Action, ActionMask, durations)
from triforce.zelda_enums import ActionKind, Direction


def test_python_schema_is_the_native_schema():
    assert tuple(k.name for k in KINDS) == _native.ACTION_KINDS
    assert tuple(d.name for d in DIRECTIONS) == _native.DIRECTIONS
    assert DURATIONS == _native.DURATIONS and WAIT_DURATIONS == _native.WAIT_DURATIONS
    assert {k.name for k in TIMED_KINDS} == set(_native.TIMED_KINDS)
    assert {k.name for k in DIRECTIONAL_KINDS} == set(_native.DIRECTIONAL_KINDS)
    assert {k.name for k in DIAGONAL_KINDS} == set(_native.DIAGONAL_KINDS)
    assert MASK_SIZE == _native.MASK_SIZE and JOINT_SIZE == len(KINDS) * len(DIRECTIONS) * len(DURATIONS)


def test_the_head_sets_today():
    assert TIMED_KINDS == {ActionKind.MOVE, ActionKind.WAIT}
    assert DIRECTIONAL_KINDS == set(ActionKind) - {ActionKind.RECORDER}
    assert DIAGONAL_KINDS == {ActionKind.BOOMERANG}
    assert (durations(ActionKind.MOVE), durations(ActionKind.WAIT)) == ((4, 8, 16, 32), (0, 4, 8, 16))


def test_every_index_triple_round_trips_through_its_text():
    """The text of every legal head combination parses back to the same indices."""
    for kind in KINDS:
        directions = DIRECTIONS if kind in DIAGONAL_KINDS else DIRECTIONS[:4]
        for direction in range(len(directions) if kind in DIRECTIONAL_KINDS else 1):
            for duration in range(len(DURATIONS) if kind in TIMED_KINDS else 1):
                action = Action.from_indices(int(kind), direction, duration)
                assert Action.parse(str(action)).to_indices().tolist() == [int(kind), direction, duration]


def test_a_plain_wait_is_the_wait_toward_link_s_facing():
    """Schema 4: 'WAIT 8' names no direction (the native session plays it toward Link's facing); 'WAIT W 0' does;
    the old length 32 is gone and a WAIT has no diagonal."""
    plain, turn = Action.parse('WAIT 8'), Action.parse('WAIT W 0')
    assert (plain.direction, plain.duration, str(plain)) == (Direction.NONE, 8, 'WAIT 8')
    assert (turn.direction, turn.duration, str(turn)) == (Direction.W, 0, 'WAIT W 0')
    assert turn.to_indices().tolist() == [int(ActionKind.WAIT), 2, 0]
    for text in ('WAIT 32', 'WAIT NE 4', 'MOVE N 0'):
        with pytest.raises(AssertionError):
            Action.parse(text)
    mask = ActionMask()
    mask.allow(ActionKind.WAIT, Direction.E)
    assert mask.is_allowed(plain) and mask.is_allowed(Action.parse('WAIT E 0'))
    assert not mask.is_allowed(turn)


def test_a_2_0_1_x_network_is_refused():
    """2.0.1.2 (the store's ``gen1-one/ppo-d9-a8-free3``) was trained on action schema 3: its WAIT heads mean an
    undirected WAIT of 4-32 frames, so this code refuses to load it (skipped where the store isn't on this disk)."""
    path = Path.home() / 'triforce-shared' / 'runs' / 'gen1-one' / 'ppo-d9-a8-free3' / registry.CHECKPOINT_NAME
    if not path.is_file():
        pytest.skip(f"no {path}")
    with pytest.raises(registry.SchemaMismatchError,
                       match=f"action schema 3, this code's is {_native.ACTION_SCHEMA_VERSION}"):
        registry.load_checkpoint(path)
    assert _native.ACTION_SCHEMA_VERSION == 4

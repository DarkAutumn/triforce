"""``triforce.actions`` is the native action schema (F145): kinds, directions, durations and which heads apply to
which kind come from ``_native``, so a change on the Rust side can't leave the Python copy silently out of step."""

from pathlib import Path

import pytest

from triforce import _native, demos, registry
from triforce.actions import (DIAGONAL_KINDS, DIRECTIONAL_KINDS, DIRECTIONS, DURATIONS, FORM_KINDS, FORM_NAMES,
                              JOINT_SIZE, KINDS, MASK_SIZE, SWORD_FORMS, TIMED_KINDS, WAIT_DURATIONS, Action,
                              ActionMask, durations)
from triforce.zelda_enums import ActionKind, Direction


def test_python_schema_is_the_native_schema():
    assert tuple(k.name for k in KINDS) == _native.ACTION_KINDS
    assert tuple(d.name for d in DIRECTIONS) == _native.DIRECTIONS
    assert DURATIONS == _native.DURATIONS and WAIT_DURATIONS == _native.WAIT_DURATIONS
    assert {k.name for k in TIMED_KINDS} == set(_native.TIMED_KINDS)
    assert {k.name for k in DIRECTIONAL_KINDS} == set(_native.DIRECTIONAL_KINDS)
    assert {k.name for k in DIAGONAL_KINDS} == set(_native.DIAGONAL_KINDS)
    assert {k.name for k in FORM_KINDS} == set(_native.FORM_KINDS) and FORM_NAMES == _native.FORM_NAMES
    assert MASK_SIZE == _native.MASK_SIZE and JOINT_SIZE == len(KINDS) * len(DIRECTIONS) * len(DURATIONS)


def test_the_head_sets_today():
    assert TIMED_KINDS == {ActionKind.MOVE, ActionKind.WAIT}
    assert DIRECTIONAL_KINDS == set(ActionKind) - {ActionKind.RECORDER}
    assert DIAGONAL_KINDS == {ActionKind.BOOMERANG}
    assert FORM_KINDS == {ActionKind.SWORD, ActionKind.BEAMS} and FORM_NAMES == ('', 'SPLIT', 'WAND', 'WAND-SPLIT')
    assert (durations(ActionKind.MOVE), durations(ActionKind.WAIT)) == ((4, 8, 16, 32), (0, 4, 8, 16))


def test_every_index_triple_round_trips_through_its_text():
    """The text of every legal head combination parses back to the same indices."""
    for kind in KINDS:
        directions = DIRECTIONS if kind in DIAGONAL_KINDS else DIRECTIONS[:4]
        for direction in range(len(directions) if kind in DIRECTIONAL_KINDS else 1):
            for duration in range(len(DURATIONS) if kind in TIMED_KINDS else len(FORM_NAMES) if kind in FORM_KINDS
                                  else 1):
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


def test_a_split_swing_is_its_kind_s_third_index():
    """Schema 5: SWORD's and BEAMS' third head is the form; 'SWORD E SPLIT' ends facing E (index 1), 'SWORD E' is
    the plain swing (index 0), and only a mask offering the split (its row's SPLIT entry) allows it."""
    split, plain = Action.parse('sword e split'), Action.parse('SWORD E')
    assert (str(split), split.to_indices().tolist()) == ('SWORD E SPLIT', [int(ActionKind.SWORD), 3, 1])
    assert (str(plain), plain.to_indices().tolist()) == ('SWORD E', [int(ActionKind.SWORD), 3, 0])
    assert Action.from_indices(int(ActionKind.BEAMS), 0, 1) == Action(ActionKind.BEAMS, Direction.N, form='SPLIT')
    for text in ('BOMB N SPLIT', 'MOVE N 16 SPLIT'):
        with pytest.raises((AssertionError, ValueError)):
            Action.parse(text)
    mask = ActionMask()
    mask.allow(ActionKind.SWORD, Direction.E)
    assert mask.is_allowed(plain) and not mask.is_allowed(split) and str(mask) == 'SWORD[E]'
    mask.duration[ActionKind.SWORD, :2] = True                       # zelda ActionMask::allow_split
    assert mask.is_allowed(split) and mask.allows_split(ActionKind.SWORD) and str(mask) == 'SWORD[E]+SPLIT'


def test_the_wand_s_forms_are_the_third_index_past_the_sword_s():
    """Schema 6 (a 100% task's alone): slots 2 and 3 are the plain swing and the split with the wand on B; a mask
    may offer them without the plain swing, the sword blocked."""
    wand, both = Action.parse('sword e wand'), Action.parse('BEAMS N WAND-SPLIT')
    assert (str(wand), wand.to_indices().tolist()) == ('SWORD E WAND', [int(ActionKind.SWORD), 3, 2])
    assert Action.from_indices(int(ActionKind.BEAMS), 0, 3) == both and SWORD_FORMS == 2
    mask = ActionMask()
    mask.allow(ActionKind.SWORD, Direction.E)
    assert not mask.is_allowed(wand)
    mask.duration[ActionKind.SWORD, [0, 1, 2, 3]] = True
    assert mask.is_allowed(wand) and str(mask) == 'SWORD[E]+SPLIT+WAND+WAND-SPLIT'
    mask.duration[ActionKind.SWORD, :2] = False
    assert str(mask) == 'SWORD[E]=WAND+WAND-SPLIT' and mask.is_allowed(wand)
    assert not mask.is_allowed(Action.parse('SWORD E')) and not mask.allows_split(ActionKind.SWORD)
    flat = mask.to_flat()
    assert demos.legal(flat, (int(ActionKind.SWORD), 3, 2)) and not demos.legal(flat, (int(ActionKind.SWORD), 3, 0))


def test_a_2_0_1_x_network_is_refused():
    """2.0.1.2 (the store's ``gen1-one/ppo-d9-a8-free3``) was trained on action schema 3: its WAIT heads mean an
    undirected WAIT of 4-32 frames, so this code refuses to load it (skipped where the store isn't on this disk)."""
    path = Path.home() / 'triforce-shared' / 'runs' / 'gen1-one' / 'ppo-d9-a8-free3' / registry.CHECKPOINT_NAME
    if not path.is_file():
        pytest.skip(f"no {path}")
    with pytest.raises(registry.SchemaMismatchError,
                       match=f"action schema 3, this code reads schemas 4 to {_native.ACTION_SCHEMA_VERSION}"):
        registry.load_checkpoint(path)
    assert (_native.OLDEST_ACTION_SCHEMA, _native.ACTION_SCHEMA_VERSION) == (4, 5)

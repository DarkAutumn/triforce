"""The v2 action schema: factored (kind × direction × duration) timed options.

Every specialist shares this schema.  A model emits three integers ``(kind, direction, duration)``.
Direction and duration only apply to some kinds; for the others the index is ignored and the mask
row is all False (the model must treat that head as not applicable).  SWORD's and BEAMS' third head
is a form instead (schema 5, ``FORM_KINDS``): 0 the plain swing, 1 the split, and in a 100% task 2 and 3
the same with the magic wand (schema 6); their row is all False where only the plain swing is offered.
Legal-action masks are computed natively (``zelda::actions``); ``ActionMask`` here only reads and writes
the flat form.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import _native
from .zelda_enums import ActionKind, Direction

ACTION_SCHEMA_VERSION = _native.ACTION_SCHEMA_VERSION
OLDEST_ACTION_SCHEMA = _native.OLDEST_ACTION_SCHEMA

# The schema comes from the native one (zelda::actions); the enums' values must be the native head indices.
KINDS = tuple(ActionKind[name] for name in _native.ACTION_KINDS)
assert [int(kind) for kind in KINDS] == list(range(len(KINDS))) and set(KINDS) == set(ActionKind), \
    "ActionKind != the native action kinds (names, order and count)"
DIRECTIONS = tuple(Direction[name] for name in _native.DIRECTIONS)
CARDINALS = tuple(d for d in DIRECTIONS if d in (Direction.N, Direction.S, Direction.W, Direction.E))
DURATIONS = tuple(int(d) for d in _native.DURATIONS)                # MOVE's lengths
WAIT_DURATIONS = tuple(int(d) for d in _native.WAIT_DURATIONS)      # WAIT's (schema 4: 0 is the turning frame alone)

NUM_KINDS = len(KINDS)
NUM_DIRECTIONS = len(DIRECTIONS)
NUM_DURATIONS = len(DURATIONS)

DIRECTION_INDEX = {d: i for i, d in enumerate(DIRECTIONS)}
DURATION_INDEX = {d: i for i, d in enumerate(DURATIONS)}
WAIT_DURATION_INDEX = {d: i for i, d in enumerate(WAIT_DURATIONS)}


def durations(kind: ActionKind) -> tuple:
    """The lengths kind's duration head indexes: WAIT's or MOVE's."""
    return WAIT_DURATIONS if kind == ActionKind.WAIT else DURATIONS


def duration_index(kind: ActionKind) -> dict:
    """Length -> duration head index for kind."""
    return WAIT_DURATION_INDEX if kind == ActionKind.WAIT else DURATION_INDEX


# Which heads apply to each kind.
TIMED_KINDS = frozenset(ActionKind[name] for name in _native.TIMED_KINDS)
DIRECTIONAL_KINDS = frozenset(ActionKind[name] for name in _native.DIRECTIONAL_KINDS)
DIAGONAL_KINDS = frozenset(ActionKind[name] for name in _native.DIAGONAL_KINDS)
# Kinds whose third head is a form (schema 5): FORM_NAMES[i], '' the plain swing, 'SPLIT' the split swing, and with the
# magic wand in them (schema 6, only where a task has `items: {wand: true}`) 'WAND' and 'WAND-SPLIT'; the first
# SWORD_FORMS are the sword's own.
FORM_KINDS = frozenset(ActionKind[name] for name in _native.FORM_KINDS)
FORM_NAMES = tuple(_native.FORM_NAMES)
SWORD_FORMS = _native.SWORD_FORMS
FORM_INDEX = {f: i for i, f in enumerate(FORM_NAMES)}
assert FORM_NAMES[0] == '' and not FORM_KINDS & TIMED_KINDS, "a form kind's third head is not a length"

# Flat mask layout: [kind (K) | direction (K×D) | duration (K×U)].
MASK_SIZE = NUM_KINDS + NUM_KINDS * NUM_DIRECTIONS + NUM_KINDS * NUM_DURATIONS
assert MASK_SIZE == _native.MASK_SIZE, "actions.py and the native action schema disagree"
# Joint actions (the search's improved policy, ZeldaPolicy.joint_log_probs): kind * 32 + direction * 4 + duration.
JOINT_SIZE = NUM_KINDS * NUM_DIRECTIONS * NUM_DURATIONS


@dataclass(frozen=True)
class Action:
    """A timed option chosen by the agent. A WAIT without a direction is a plain WAIT (the way Link faces; the
    native session plays it as the WAIT toward his facing). ``form``: a FORM_KINDS swing's form ('' plain, 'SPLIT':
    pressed facing away from ``direction``, turning to it; ``direction`` is the side it ends on; 'WAND' and
    'WAND-SPLIT': the same two with the magic wand on B's button, pressed on the sword's frame)."""
    kind: ActionKind
    direction: Direction = Direction.NONE
    duration: int = 0
    form: str = ''

    def __post_init__(self):
        if self.kind in DIRECTIONAL_KINDS and not (self.kind == ActionKind.WAIT and self.direction == Direction.NONE):
            assert self.direction in DIRECTION_INDEX, f"{self.kind.name} requires a direction"
            assert self.kind in DIAGONAL_KINDS or self.direction in CARDINALS, \
                f"{self.kind.name} does not support diagonal {self.direction.name}"
        if self.kind in TIMED_KINDS:
            assert self.duration in duration_index(self.kind), \
                f"{self.kind.name} requires a duration in {durations(self.kind)}"
        assert self.form == '' or (self.kind in FORM_KINDS and self.form in FORM_INDEX), \
            f"{self.kind.name} has no form {self.form!r}"

    @staticmethod
    def from_indices(kind: int, direction: int, duration: int) -> 'Action':
        """Builds an action from head outputs, ignoring heads that don't apply to the kind (for SWORD and BEAMS the
        third head is the form, ``FORM_NAMES``)."""
        kind = ActionKind(int(kind))
        dir_value = DIRECTIONS[int(direction)] if kind in DIRECTIONAL_KINDS else Direction.NONE
        dur_value = durations(kind)[int(duration)] if kind in TIMED_KINDS else 0
        # An index past the forms is no form: the Action's own check refuses it (AssertionError, as for a diagonal).
        index = int(duration)
        form = (FORM_NAMES[index] if 0 <= index < len(FORM_NAMES) else f'#{index}') if kind in FORM_KINDS else ''
        return Action(kind, dir_value, dur_value, form)

    def to_indices(self) -> np.ndarray:
        """(kind, direction, duration) head indices; non-applicable heads are 0. A plain WAIT has no direction index
        (it is Link's facing, which the native session resolves): ValueError."""
        if self.kind == ActionKind.WAIT and self.direction == Direction.NONE:
            raise ValueError(f"{self}: a plain WAIT has no direction index (Link's facing); name its direction")
        third = duration_index(self.kind).get(self.duration, 0) if self.kind in TIMED_KINDS else FORM_INDEX[self.form]
        return np.array([int(self.kind),
                         DIRECTION_INDEX.get(self.direction, 0) if self.kind in DIRECTIONAL_KINDS else 0,
                         third],
                        dtype=np.int64)

    def __str__(self):
        parts = [self.kind.name]
        if self.kind in DIRECTIONAL_KINDS and self.direction != Direction.NONE:
            parts.append(self.direction.name)
        if self.kind in TIMED_KINDS:
            parts.append(str(self.duration))
        if self.form:
            parts.append(self.form)
        return ' '.join(parts)

    @staticmethod
    def parse(text: str) -> 'Action':
        """Parses 'MOVE N 16', 'sword e', 'sword e split', 'beams n wand-split', 'wait 8', 'wait w 0',
        'boomerang nw'."""
        parts = text.upper().split()
        kind = ActionKind[parts[0]]
        rest = parts[1:]
        direction, duration, form = Direction.NONE, 0, ''
        plain_wait = kind == ActionKind.WAIT and (not rest or rest[0] not in Direction.__members__)
        if kind in DIRECTIONAL_KINDS and not plain_wait:
            direction = Direction[rest.pop(0)]
        if kind in TIMED_KINDS:
            duration = int(rest.pop(0)) if rest else 16
        if kind in FORM_KINDS and rest and rest[0] in FORM_INDEX:
            form = rest.pop(0)
        if rest:
            raise ValueError(f"Unexpected tokens in action '{text}': {rest}")
        return Action(kind, direction, duration, form)


class ActionMask:
    """Legal actions as three boolean arrays: kind[K], direction[K, D], duration[K, U]."""
    def __init__(self):
        self.kind = np.zeros(NUM_KINDS, dtype=bool)
        self.direction = np.zeros((NUM_KINDS, NUM_DIRECTIONS), dtype=bool)
        self.duration = np.zeros((NUM_KINDS, NUM_DURATIONS), dtype=bool)

    def allow(self, kind: ActionKind, direction: Optional[Direction] = None):
        """Allows kind (with direction, if it is directional).  Timed kinds get every duration."""
        self.kind[kind] = True
        if direction is not None:
            self.direction[kind, DIRECTION_INDEX[direction]] = True
        if kind in TIMED_KINDS:
            self.duration[kind, :] = True

    def is_allowed(self, action: Action) -> bool:
        """Whether a concrete action is legal under this mask (a plain WAIT wherever WAIT is)."""
        if not self.kind[action.kind]:
            return False
        kind_forms = self.forms(action.kind) if action.kind in FORM_KINDS else None
        plain_wait = action.kind == ActionKind.WAIT and action.direction == Direction.NONE
        if action.kind in DIRECTIONAL_KINDS and not plain_wait \
                and not self.direction[action.kind, DIRECTION_INDEX[action.direction]]:
            return False
        if action.kind in TIMED_KINDS and not self.duration[action.kind, duration_index(action.kind)[action.duration]]:
            return False
        return kind_forms is None or action.form in kind_forms

    def forms(self, kind: ActionKind) -> list:
        """The forms of kind's swing the mask offers, in the head's order: the plain swing alone where its row is all
        False; with the sword blocked the wand's without it (``zelda::actions::ActionMask::forms``)."""
        if kind not in FORM_KINDS or not self.kind[kind]:
            return []
        row = self.duration[kind]
        return [form for form, offered in zip(FORM_NAMES, row) if offered] if row.any() else ['']

    def allows_split(self, kind: ActionKind) -> bool:
        """Whether kind's split swing is offered (its third-head row's SPLIT entry, zelda ActionMask::allow_split)."""
        return 'SPLIT' in self.forms(kind)

    def directions(self, kind: ActionKind):
        """Allowed directions for kind."""
        return [d for i, d in enumerate(DIRECTIONS) if self.direction[kind, i]]

    def to_flat(self) -> np.ndarray:
        """Flat bool[MASK_SIZE] for observation/rollout storage."""
        return np.concatenate([self.kind, self.direction.ravel(), self.duration.ravel()])

    @staticmethod
    def from_flat(flat: np.ndarray) -> 'ActionMask':
        """Inverse of to_flat."""
        mask = ActionMask()
        k, d = NUM_KINDS, NUM_KINDS * NUM_DIRECTIONS
        mask.kind = flat[:k].astype(bool)
        mask.direction = flat[k:k + d].reshape(NUM_KINDS, NUM_DIRECTIONS).astype(bool)
        mask.duration = flat[k + d:].reshape(NUM_KINDS, NUM_DURATIONS).astype(bool)
        return mask

    def __str__(self):
        parts = []
        for kind in KINDS:
            if not self.kind[kind]:
                continue
            text = kind.name
            if kind in DIRECTIONAL_KINDS:
                text += '[' + ','.join(d.name for d in self.directions(kind)) + ']'
            forms = self.forms(kind)
            if len(forms) > 1 or forms[:1] not in ([], ['']):
                text += ('+' if '' in forms else '=') + '+'.join(form for form in forms if form)
            parts.append(text)
        return ' '.join(parts)

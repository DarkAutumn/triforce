"""Demonstrations: (observation, action mask, action) rows recorded from a scripted rule, cloned during PPO.

``train --demos FILE --demo-coeff C`` adds ``C × −log π(action | observation)`` over the file's rows to every PPO
minibatch (a minibatch-sized sample when the file holds more rows; ``PPO.demo_batch``, the term best-of-N fills with
the policy's own best runs).  A file is a NumPy ``.npz`` written by :func:`save_demos`: ``obs/<key>`` for every
observation key, ``mask`` and ``actions`` (``[rows, 3]``: kind, direction, duration indices, as ``EnvPool`` records
them).  A duration of :data:`ANY_DURATION` (-1) clones the row's kind and direction only: the rule's pace there is
not taught (round 25 §5: cloned in full, a rule's short steps spread to the family's other rooms).
``scripts/experiments/r25_d5_37_tracks.py --demos`` writes one for level 5 room 0x37 (round 25).

A task may declare its own (round 40): ``demos: {files: [NAME, ...], coeff: C}``, the names under the ``demos`` data
folder (``triforce.inputs.task_demos``); ``train`` and ``lab.train`` clone them with what ``--demos`` adds, and
``--no-task-demos`` leaves them out (an arm "that run, except the demonstrations"); :func:`recipe` makes the list.
``groups: [NAME, ...]`` beside ``files`` (one group a file) weighs the rows by group: every group an equal share of
the rows each minibatch draws, its files' rows pooled inside it (:func:`row_weights`, ``ppo.demo_pick``); without
it every row of every file is equally likely, as before.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from . import _native
from .model import MASK_KEY, WAND_KEY

ANY_DURATION = -1
DEFAULT_COEFF = 0.2         # the cloning weight when neither the command line nor a task names one

_DIRECTIONS = list(_native.DIRECTIONS)
_DURATIONS = [int(d) for d in _native.DURATIONS]
_WAIT_DURATIONS = [int(d) for d in _native.WAIT_DURATIONS]
_KINDS = list(_native.ACTION_KINDS)
_FORM_NAMES = list(_native.FORM_NAMES)
_FORM_KINDS = [_KINDS.index(k) for k in _native.FORM_KINDS]


def action_indices(text: str, facing: Optional[str] = None) -> tuple[int, int, int]:
    """``'MOVE W 4'`` / ``'SWORD N'`` / ``'SWORD N SPLIT'`` / ``'WAIT E 8'`` as (kind, direction, duration) indices; a
    part the kind doesn't take is 0 (what the policy's masked heads score; SWORD's and BEAMS' third index is the form,
    0 the plain swing). A plain ``'WAIT 8'`` is the WAIT toward Link's ``facing`` (``'N'``, ...; :func:`facing_of`):
    schema 4 trains WAIT's direction, which the text alone doesn't know (ValueError without one)."""
    kind, *rest = text.split()
    if kind == 'WAIT' and not any(part in _DIRECTIONS for part in rest):
        if facing is None:
            raise ValueError(f"{text!r}: a plain WAIT needs Link's facing")
        rest = [facing, *rest]
    lengths = _WAIT_DURATIONS if kind == 'WAIT' else _DURATIONS
    direction = duration = 0
    for part in rest:
        if part in _DIRECTIONS:
            direction = _DIRECTIONS.index(part)
        elif part in _FORM_NAMES:
            duration = _FORM_NAMES.index(part)
        else:
            duration = lengths.index(int(part))
    return _KINDS.index(kind), direction, duration


_FACING_COLUMNS = [list(_native.LINK_FEATURES).index(f'facing_{d}') for d in 'NSWE']


def facing_of(obs: dict) -> str:
    """The way Link faces in an observation (its ``link`` facing one-hot): a plain WAIT's direction."""
    return 'NSWE'[int(np.argmax(np.asarray(obs['link'])[..., _FACING_COLUMNS]))]


def legal(mask, indices: tuple[int, int, int]) -> bool:
    """Whether the action mask (``[kinds | kinds × directions | kinds × durations]``) allows the action: its kind,
    and its direction and duration where the kind's row offers any; a swing's form (a form kind's third index) where
    its row offers it, an all-False row being the plain swing alone."""
    mask = np.asarray(mask).astype(bool)
    kind, direction, duration = indices
    kinds, directions, durations = len(_KINDS), len(_DIRECTIONS), len(_DURATIONS)
    dir_row = mask[kinds + kind * directions:kinds + (kind + 1) * directions]
    dur_start = kinds + kinds * directions
    dur_row = mask[dur_start + kind * durations:dur_start + (kind + 1) * durations]
    split = kind in _FORM_KINDS and duration > 0
    return bool(mask[kind]) and (not dir_row.any() or bool(dir_row[direction])) and \
        (not (dur_row.any() or split) or bool(dur_row[duration]))


UNGROUPED = '(ungrouped)'  # the group of the files no task groups, when another task's files are grouped


def recipe(declared, extra, coeff: Optional[float]) -> tuple[Optional[list[str]], float, Optional[list[str]]]:
    """The demonstration files a training clones, their weight and their groups: every task's declared files
    (``declared``: [(files, coeff, groups)] as ``inputs.task_demos`` returns them, one a task), then the command
    line's ``extra``; the weight is ``coeff`` (``--demo-coeff``) when given, else the tasks' own (they must agree:
    SystemExit), else ``DEFAULT_COEFF``; the groups one a file when some task groups its files (a group's name
    prefixed with its task's index when several tasks declare files; files no task groups, ``--demos``'s too, are
    :data:`UNGROUPED`), else None (every row equally likely).  No file: (None, the weight, None)."""
    files = [str(path) for found, _, _ in declared for path in found] + list(extra or ())
    weights = sorted({weight for found, weight, _ in declared if found and weight is not None})
    if coeff is None:
        if len(weights) > 1:
            raise SystemExit(f"the tasks' demos weigh {weights}: one cloning weight trains them all; name it with "
                             f"--demo-coeff")
        coeff = weights[0] if weights else DEFAULT_COEFF
    groups = None
    if any(found and names is not None for found, _, names in declared):
        many = sum(1 for found, _, _ in declared if found) > 1
        groups = [UNGROUPED if names is None else f'{task}:{names[i]}' if many else names[i]
                  for task, (found, _, names) in enumerate(declared) for i in range(len(found))]
        groups += [UNGROUPED] * len(extra or ())
    return (files or None), coeff, groups


def row_weights(paths, groups) -> Optional[torch.Tensor]:
    """Each row's chance to be drawn (``load_demos``' row order) when ``groups`` (one name a file) weighs them: every
    group the same share, split evenly over its files' rows.  None without groups (every row equally likely)."""
    if groups is None:
        return None
    if len(groups) != len(paths):
        raise ValueError(f"{len(groups)} groups for {len(paths)} demonstration files: one a file")
    counts = []
    for path in paths:
        with np.load(path) as data:
            counts.append(int(data['actions'].shape[0]))
    totals: dict[str, int] = {}
    for group, count in zip(groups, counts):
        totals[group] = totals.get(group, 0) + count
    share = 1.0 / len(totals)
    per_row = torch.tensor([share / totals[group] for group in groups], dtype=torch.float64)
    return torch.repeat_interleave(per_row, torch.tensor(counts))


class DemoRecorder:
    """Collects rows: ``add(obs, action_text)`` for every decision of a kept episode (see ``keep``/``drop``)."""

    def __init__(self):
        self.rows: list[tuple[dict, tuple[int, int, int]]] = []
        self.pending: list[tuple[dict, tuple[int, int, int]]] = []

    def add(self, obs: dict, action: str, repeat: int = 1, any_duration: bool = False):
        """One decision of the episode being played; ``obs`` must carry the action mask, and the action must be
        legal under it (ValueError).  ``repeat`` writes the row that many times: a rare decision (a swing among
        hundreds of steps) weighs that much more in the cloning loss.  ``any_duration`` clones the row's kind and
        direction only (:data:`ANY_DURATION`)."""
        indices = action_indices(action, facing_of(obs) if action.split()[0] == 'WAIT' else None)
        if not legal(obs[MASK_KEY], indices):
            raise ValueError(f"{action} is masked")
        if any_duration:
            indices = (indices[0], indices[1], ANY_DURATION)
        row = ({k: np.array(v) for k, v in obs.items()}, indices)
        self.pending += [row] * repeat

    def keep(self):
        """The episode's decisions join the rows."""
        self.rows += self.pending
        self.pending = []

    def drop(self):
        """The episode's decisions are discarded."""
        self.pending = []

    def save(self, path) -> int:
        """Writes the rows (``save_demos``); returns their number."""
        save_demos(path, [obs for obs, _ in self.rows], [action for _, action in self.rows])
        return len(self.rows)


def demo_arrays(observations: list[dict], actions: list[tuple[int, int, int]]) -> dict:
    """Demonstration rows as a file holds them: ``obs/<key>`` for every observation key but the mask, ``mask`` and
    ``actions``."""
    if not observations:
        raise ValueError("no demonstration rows to save")
    keys = sorted(observations[0])
    if MASK_KEY not in keys:
        raise ValueError(f"demonstration observations need '{MASK_KEY}'")
    arrays = {f'obs/{k}': np.stack([np.asarray(o[k]) for o in observations]) for k in keys if k != MASK_KEY}
    arrays['mask'] = np.stack([np.asarray(o[MASK_KEY]) for o in observations]).astype(bool)
    arrays['actions'] = np.asarray(actions, dtype=np.int64).reshape(-1, 3)
    return arrays


def save_demos(path, observations: list[dict], actions: list[tuple[int, int, int]]):
    """Writes demonstration rows to ``path`` (``.npz``), with the action schema their indices are in
    (``action_schema``: :func:`load_demos` refuses another)."""
    write_demos(path, demo_arrays(observations, actions))


SWITCHES_KEY = 'obs_switches'  # a file's recorded `obs:` switches (JSON), where its writer knew them


def write_demos(path, arrays: dict, switches: Optional[dict] = None):
    """Writes rows as :func:`demo_arrays` gives them (several sets concatenated key by key: the mined
    demonstrations, ``visit_index demos``) to ``path`` (``.npz``), with this code's action schema and, given, the task's
    ``obs:`` switches the rows were recorded with (:data:`SWITCHES_KEY`: ``lab.recipe.check_demos`` reads them, where
    an all-zero block cannot tell an empty room from a switch left off)."""
    schema = _native.WAND_ACTION_SCHEMA if f'obs/{WAND_KEY}' in arrays else _native.ACTION_SCHEMA_VERSION
    arrays = {**arrays, 'action_schema': np.asarray(schema, dtype=np.int64)}
    if switches is not None:
        arrays[SWITCHES_KEY] = np.asarray(json.dumps(switches, sort_keys=True))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as file:
        np.savez_compressed(file, **arrays)


def recorded_switches(data) -> Optional[dict]:
    """The ``obs:`` switches a loaded file says it was recorded with (:func:`write_demos`), None when it doesn't."""
    return json.loads(str(data[SWITCHES_KEY])) if SWITCHES_KEY in data.files else None


def load_demos(paths) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Reads one or more demonstration files as ``PPO.demo_batch``: (obs, masks, actions) tensors.  A file recorded
    on an action schema this code doesn't read (or before files named theirs: schema 3 and older) is refused
    (ValueError): its index triples mean other actions (schema 4 gave WAIT a direction and the lengths 0-16).  A
    schema 4 file reads as it is when its SWORD and BEAMS rows are plain swings (third index 0 or
    :data:`ANY_DURATION`): schema 5 only gave that head the split (index 1), which schema 4 never offered.  Rows with
    the magic wand's keys (a 100% task's) are in schema 6."""
    parts = []
    for path in paths:
        with np.load(path) as data:
            parts.append({k: data[k] for k in data.files})
        schema = int(parts[-1]['action_schema']) if 'action_schema' in parts[-1] else None
        rows = parts[-1]['actions']
        if f'obs/{WAND_KEY}' in parts[-1]:
            if schema != _native.WAND_ACTION_SCHEMA:
                raise ValueError(f"{path}: rows with the magic wand's keys under action schema {schema}, not "
                                 f"{_native.WAND_ACTION_SCHEMA}")
            continue
        if schema is None or not _native.OLDEST_ACTION_SCHEMA <= schema <= _native.ACTION_SCHEMA_VERSION:
            raise ValueError(f"{path}: demonstrations of action schema {schema or '3 or older'}, this code reads "
                             f"{_native.OLDEST_ACTION_SCHEMA} to {_native.ACTION_SCHEMA_VERSION}: record them again")
        if schema < _native.ACTION_SCHEMA_VERSION and (np.isin(rows[:, 0], _FORM_KINDS) & (rows[:, 2] > 0)).any():
            raise ValueError(f"{path}: action schema {schema} demonstrations with a swing's third index past 0, "
                             "which schema 5 reads as a split: record them again")
    keys = sorted(k for k in parts[0] if k.startswith('obs/'))
    for part, path in zip(parts, paths):
        if sorted(k for k in part if k.startswith('obs/')) != keys:
            raise ValueError(f"{path}: observation keys differ from {paths[0]}")
    obs = {k[len('obs/'):]: torch.as_tensor(np.concatenate([p[k] for p in parts])) for k in keys}
    masks = torch.as_tensor(np.concatenate([p['mask'] for p in parts])).bool()
    actions = torch.as_tensor(np.concatenate([p['actions'] for p in parts])).long()
    for value in obs.values():
        if value.shape[0] != actions.shape[0]:
            raise ValueError("demonstration files hold observation and action rows of different counts")
    if masks.shape[0] != actions.shape[0]:
        raise ValueError("demonstration files hold mask and action rows of different counts")
    return obs, masks, actions

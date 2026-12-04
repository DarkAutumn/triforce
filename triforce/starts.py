"""What a generation's tasks start their episodes with, held against the generation's defaults (2.0.3.0; the owner,
Dec 3: "Training starts match real play").

A generation's tasks (``specialists/<route>/<family>.yaml``) extend ``specialists/<route>/_generation.yaml``, which
states the default hearts and bombs draws (``ram_randomization``'s ``DRAW_SETTINGS``), the model whose whole games
the arrivals come from (``arrivals_from``), the share of resets that start from that model's harvested arrival
states (``harvested_fraction``) and that staged kills are off (``room_kills: null``,
``room_kills_need_evidence``). Two rules follow, checked here for the python suite
(``tests/test_starts.py``) and the preflight reports (``scripts/training_starts.py``, ``training_inputs.py``):

- **A task that draws its hearts or bombs otherwise says why** ("the hearts and bombs draws are refitted from
  2.0.2.0's whole games by default, a task differing only for a stated reason"): every draw setting whose resolved
  value is not the generation's needs an entry in the task's ``ram_randomization.reasons`` (``draw_overrides``,
  ``unreasoned``). The native loader checks that a reason names a draw setting and says something; it cannot know
  the generation's defaults, so the difference is found here.
- **A staged kill needs its evidence** ("staged kills are off by default, kept only where a from-scratch teacher
  can't learn the room otherwise, with the evidence written down"): the native loader refuses a ``room_kills`` entry
  without a ``room_kills_evidence`` entry under the generation's switch; ``staged`` lists a task's entries with
  their evidence, and ``unjustified`` those without (a task that does not extend the generation's file).
"""

from pathlib import Path
from typing import Optional

import yaml

from . import _native
from .paths import SPECIALISTS_DIR

DRAW_SETTINGS = tuple(_native.DRAW_SETTINGS)
GENERATION = '_generation.yaml'


def generation_file(route: str) -> Path:
    """``specialists/<route>/_generation.yaml``: the generation's common block."""
    return SPECIALISTS_DIR / route / GENERATION


def generation_defaults(route: str) -> dict:
    """The generation's defaults for ``route``'s tasks, read from its common block as written: ``draws`` (each of
    ``DRAW_SETTINGS`` it states; one it leaves out: None, not drawn), ``arrivals_from`` and
    ``harvested_fraction``."""
    block = yaml.safe_load(generation_file(route).read_text(encoding='utf-8')) or {}
    draws = block.get('ram_randomization') or {}
    return {'draws': {key: _value(draws.get(key)) for key in DRAW_SETTINGS},
            'arrivals_from': block.get('arrivals_from'), 'harvested_fraction': block.get('harvested_fraction', 0)}


def _value(value):
    """A draw setting as compared: an empty map or list is the setting left out; a range is a list."""
    if value in (None, {}, []):
        return None
    return list(value) if isinstance(value, tuple) else value


def draw_overrides(effective: dict, defaults: dict) -> list[dict]:
    """The draw settings of a task (its resolved config, ``SpecialistConfig.to_dict()``) that differ from the
    generation's (``generation_defaults``): ``{'setting', 'value', 'default', 'reason'}`` each (``reason`` None:
    the task gives none)."""
    spec = effective.get('ram_randomization') or {}
    reasons = spec.get('reasons') or {}
    return [{'setting': key, 'value': _value(spec.get(key)), 'default': defaults['draws'][key],
             'reason': reasons.get(key)}
            for key in DRAW_SETTINGS if _value(spec.get(key)) != defaults['draws'][key]]


def unreasoned(effective: dict, defaults: dict) -> list[str]:
    """The draw settings a task draws otherwise than its generation without saying why."""
    return [o['setting'] for o in draw_overrides(effective, defaults) if not o['reason']]


def idle_reasons(effective: dict, defaults: dict) -> list[str]:
    """The settings a task gives a reason for although it draws them as its generation does (a reason left behind
    after the difference went)."""
    differing = {o['setting'] for o in draw_overrides(effective, defaults)}
    return sorted(set((effective.get('ram_randomization') or {}).get('reasons') or {}) - differing)


def staged(effective: dict) -> list[dict]:
    """A task's staged kills: ``{'room', 'range', 'evidence'}`` per ``room_kills`` entry (``evidence`` None: none
    written)."""
    spec = effective.get('ram_randomization') or {}
    evidence = spec.get('room_kills_evidence') or {}
    return [{'room': room, 'range': list(kills), 'evidence': evidence.get(room)}
            for room, kills in sorted((spec.get('room_kills') or {}).items())]


def unjustified(effective: dict) -> list[str]:
    """The rooms a task stages kills in without evidence."""
    return [entry['room'] for entry in staged(effective) if not entry['evidence']]


def route_tasks(route: str) -> list[str]:
    """The policy keys of ``route``'s own tasks (``specialists/<route>/<family>.yaml``), sorted."""
    return sorted(f'{path.stem}@{route}' for path in (SPECIALISTS_DIR / route).glob('*.yaml')
                  if not path.name.startswith('_'))


def task_problems(key: str, effective: Optional[dict] = None) -> dict:
    """The start rules ``key``'s task breaks (``family@route``; ``effective``: its resolved config, default as it
    loads now): ``{'unreasoned': [settings], 'idle_reasons': [settings], 'unjustified': [rooms],
    'ungoverned': bool}``; ``ungoverned``: the task is not under the generation's staged-kill switch
    (``room_kills_need_evidence``: it does not extend the generation's block)."""
    if effective is None:
        from .lab.collect import task_yaml          # pylint: disable=import-outside-toplevel
        from .specialist import load_specialist     # pylint: disable=import-outside-toplevel
        effective = load_specialist(task_yaml(key)).to_dict()
    defaults = generation_defaults(key.split('@')[1])
    return {'unreasoned': unreasoned(effective, defaults), 'idle_reasons': idle_reasons(effective, defaults),
            'unjustified': unjustified(effective),
            'ungoverned': not (effective.get('ram_randomization') or {}).get('room_kills_need_evidence')}

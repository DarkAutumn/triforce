"""Structured (no-pixel) observations, design §4.2/§4.3 and docs/architecture.md 'Observation'.

Observations are built natively (``env::observation``); this module turns the native ``OBS_SPEC`` into the
gymnasium space the policy network is built from.  Feature names, in order, are in ``ROOM_STATE_FEATURES``,
``LINK_FEATURES``, ``ENTITY_FEATURES``, ``HISTORY_FEATURES``, ``OBJECTIVE_FEATURES`` and ``TARGET_FEATURES``; schema
7's per-entity token blocks ``entity_rel`` and ``entity_contact`` in ``ENTITY_REL_FEATURES`` and
``ENTITY_CONTACT_FEATURES`` (``_native.danger_blocks`` computes them from a RAM snapshot, a tile grid and the entity
features), schema 8's ``entity_threat`` in ``ENTITY_THREAT_FEATURES`` (``_native.threat_blocks``; filled with
``obs.threat`` on), schema 9's ``chase`` and ``entity_chase`` in ``CHASE_FEATURES`` and ``ENTITY_CHASE_FEATURES``
(``_native.chase_blocks`` from a RAM snapshot; filled with ``obs.chase`` on), schema 10's ``entity_shooter`` in
``ENTITY_SHOOTER_FEATURES`` and schema 11's ``entity_wizzrobe`` in ``ENTITY_WIZZROBE_FEATURES`` (always filled, from
RAM and the frames watched: ``_native.Watch``; docs/observation-2.0.2.0.md).  Schema 15's ``wand`` and ``entity_wand``
(``WAND_FEATURES``, ``ENTITY_WAND_FEATURES``) are only in the observations of a 100% task that offers the magic wand.
"""

import gymnasium as gym
import numpy as np

from ._native import (CHASE_FEATURES, ENTITY_CHASE_FEATURES, ENTITY_CONTACT_FEATURES, ENTITY_FEATURES,
                      ENTITY_REL_FEATURES, ENTITY_SHOOTER_FEATURES, ENTITY_THREAT_FEATURES, ENTITY_VOCAB,
                      ENTITY_WAND_FEATURES, ENTITY_WIZZROBE_FEATURES, HISTORY_FEATURES, LINK_FEATURES,
                      NUM_ENTITY_SLOTS, NUM_TILE_CLASSES, OBJECTIVE_FEATURES, OBS_SCHEMA_VERSION, OBS_SPEC,
                      ROOM_STATE_FEATURES, ROOM_VOCAB, TARGET_FEATURES, WAND_FEATURES, WAND_OBS_SCHEMA, WAND_OBS_SPEC)

__all__ = ['CHASE_FEATURES', 'ENTITY_CHASE_FEATURES', 'ENTITY_CONTACT_FEATURES', 'ENTITY_FEATURES',
           'ENTITY_REL_FEATURES', 'ENTITY_SHOOTER_FEATURES', 'ENTITY_THREAT_FEATURES', 'ENTITY_VOCAB',
           'ENTITY_WAND_FEATURES', 'ENTITY_WIZZROBE_FEATURES', 'HISTORY_FEATURES', 'LINK_FEATURES', 'NUM_ENTITY_SLOTS',
           'NUM_TILE_CLASSES', 'OBJECTIVE_FEATURES', 'OBS_SCHEMA_VERSION', 'OBS_SPEC', 'ROOM_STATE_FEATURES',
           'ROOM_VOCAB', 'TARGET_FEATURES', 'WAND_FEATURES', 'WAND_OBS_SCHEMA', 'WAND_OBS_SPEC', 'observation_space']

_DTYPES = {'int64': np.int64, 'float32': np.float32, 'bool': bool}


def observation_space(wand: bool = False) -> gym.spaces.Dict:
    """The gymnasium space of every observation, in ``OBS_SPEC`` key order; with ``wand`` a 100% task's
    (``items: {wand: true}``), which has ``WAND_OBS_SPEC``'s two keys after them."""
    space = {}
    for key, spec in (OBS_SPEC | WAND_OBS_SPEC if wand else OBS_SPEC).items():
        dtype = _DTYPES[spec['dtype']]
        low, high = spec['low'], spec['high']
        if dtype is not np.float32:
            low, high = int(low), int(high)
        space[key] = gym.spaces.Box(low, high, tuple(spec['shape']), dtype=dtype)
    return gym.spaces.Dict(space)

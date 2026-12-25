"""The lean PPO update of the lab trainer (docs/performance.md "The lean update"): the same update with less moved to
the card and nothing computed twice. ``TRIFORCE_PPO_LEAN`` sets its level, read when a run starts and recorded in its
manifest (``training.switches.lean``); a resumed run keeps its own.

- 0: the update as it was.
- 1, the same bits: the rollout goes to the card once (``RolloutBuffer.upload``), in narrow integer types and without
  the blocks the network does not read; the recompute, the teachers and the update read that copy. A teacher whose
  weight is 0 is not run. One loop computes every family's returns. The rehearsal's rows live in the card's memory once
  they are known to fit (``lab.rehearse.Rehearsal.place``).
- 2, the same mathematics in another order: also, each different tile grid is encoded once (``once_each``; a rollout
  holds under a hundred, a rehearsal cache a few hundred), the last transformer layer computes Link's token alone
  (``HitNet.link_only``), and the hit head's held-out reading comes from the recompute's pass.

A network kind has the highest level proven for it (``LabNet.lean``); the others stay at 0."""

import os
from typing import Optional

import numpy as np
import torch

LEAN_ENV = 'TRIFORCE_PPO_LEAN'
# '0': the lean update without torch's deterministic kernels. With them (for the whole process) an update repeats bit for
# bit; without them the gradients of what is gathered by number, the embeddings and the table of grids, add up in no
# fixed order. They cost nothing measurable at level 2. Recorded as ``training.switches.deterministic``.
DETERMINISTIC_ENV = 'TRIFORCE_PPO_DETERMINISTIC'

# Observation blocks of small integers, by the type a distillation cache stores them in: moved and kept so, widened to
# int64 as a minibatch is gathered (``take_rows``).
NARROW = {'room_id': np.int16, 'entity_types': np.uint8, 'grid': np.uint8}
# In place of ``grid`` where each different one is encoded once: the different grids ``[G, H, W]`` (not a row's: gathers
# leave it whole) and each row's number among them ``[B]``.
GRID_TABLE = 'grid_table'
GRID_ROW = 'grid_row'
HASH_CHUNK = 16384


def requested() -> int:
    """``TRIFORCE_PPO_LEAN``: 0, 1 or 2 (the default)."""
    text = os.environ.get(LEAN_ENV) or '2'
    if text not in ('0', '1', '2'):
        raise SystemExit(f"{LEAN_ENV}={text}: 0, 1 or 2")
    return int(text)


def level_for(network, wanted: int) -> tuple[int, Optional[str]]:
    """(the level ``network`` trains at, why that is below ``wanted`` or None)."""
    proven = getattr(network, 'lean', 0)
    if wanted > proven:
        return proven, f"level {proven} is the highest proven for {type(network).__name__}"
    if wanted:
        spec = network.config.obs_spec
        wide = [k for k, kind in NARROW.items() if k in spec and spec[k]['vocab'] - 1 > np.iinfo(kind).max]
        if wide:
            return 0, f"{', '.join(wide)} holds more values than {NARROW[wide[0]].__name__}"
    return wanted, None


def use_deterministic_kernels():
    """``DETERMINISTIC_ENV``'s effect; called before anything uses the card."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False     # a debugging aid that fills every new tensor


def take_rows(obs: dict, rows) -> dict:
    """``rows`` of the observations ``obs``, the narrow blocks as int64; the table of grids whole."""
    return {k: v if k == GRID_TABLE else v[rows].long() if k in NARROW else v[rows] for k, v in obs.items()}


def once_each(grids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(the different grids of ``grids`` ``[N, H, W]``, each row's number among them ``[N]``). Grouped by a hash, then
    every row compared with the grid it was given; a hash two grids share falls back to comparing them all."""
    generator = torch.Generator(grids.device).manual_seed(1)
    weights = torch.randint(-2 ** 62, 2 ** 62, (grids.shape[1:].numel(),), device=grids.device, generator=generator)
    keys = torch.cat([(part.flatten(1).long() * weights).sum(1) for part in grids.split(HASH_CHUNK)])
    _, number, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    first = torch.argsort(number, stable=True)[counts.cumsum(0) - counts]
    table = grids[first]
    if all(torch.equal(table[n], part) for n, part in zip(number.split(HASH_CHUNK), grids.split(HASH_CHUNK))):
        return table, number
    return torch.unique(grids, dim=0, return_inverse=True)


def with_grids(obs: dict) -> dict:
    """``obs`` with each row's grid again in place of its number (a network that does not encode a table)."""
    if GRID_TABLE not in obs:
        return obs
    return {**{k: v for k, v in obs.items() if k not in (GRID_TABLE, GRID_ROW)},
            'grid': obs[GRID_TABLE][obs[GRID_ROW]].long()}

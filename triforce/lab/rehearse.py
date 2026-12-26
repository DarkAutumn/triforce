"""Rehearsal: teacher-labelled rows of tasks a lab run does not roll out, so a network trained on some families keeps
playing the others (``python -m triforce.lab.train --rehearse CACHE``; docs/lab.md "Rehearsal").

The rows are a distillation cache (``scripts/experiments/r36_merge_distill.py cache``: one ``.npy`` a field, the
teachers' joint log-probs as float16, each row's key in ``key.npy``, the key names in ``cache.json``).  ``rows`` of
them, the same number from every key named, are read into host memory once; every PPO minibatch adds
``coeff`` · KL(teacher ‖ π_θ) on a sample of them as large as the minibatch (``ppo.PPO.rehearsal``), and with
``--rehearse-value-coeff`` that · ½(V_θ − V_teacher)² on the same rows: without it nothing holds a rehearsed task's value.

The lean update (``triforce.lean``) draws the same rows from the card's own memory (``place``), of the blocks the
network reads alone (``reads``), and at level 2 numbers the different grids (``number_grids``)."""
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..lean import GRID_ROW, GRID_TABLE, NARROW, once_each
from ..nets.serve import flag

LONG_FIELDS = tuple(NARROW)
# ``TRIFORCE_REHEARSE_STAGED=0``: a draw gathered and copied a field at a time from pageable memory (as before
# Perf56, but of the narrow fields the rows now keep, widened after the copy: not the old int64 host gather);
# else on the GPU one pinned buffer a field, copied asynchronously (``Rehearsal._staged``). The same rows, values and
# order either way.
STAGED_ENV = 'TRIFORCE_REHEARSE_STAGED'
# ``TRIFORCE_REHEARSE_CARD=0``: the lean update leaves the rows in host memory (a run that shares the card and should
# leave the room to the other). The same draws either way.
CARD_ENV = 'TRIFORCE_REHEARSE_CARD'
# The card's memory ``place`` leaves free beside the rows: what the desktop and the network server still ask for.
PLACE_MARGIN = 2 << 30


class Rehearsal:
    """A fixed sample of a cache's rows for ``keys`` (drawn with ``seed``), drawn per minibatch (with ``draw_seed``,
    default ``seed``: a resumed run's draws go on fresh, its rows stay the run's). ``reads``: only these observation
    blocks are kept (None: all of the cache's). ``values``: the teachers' values of the rows are kept too."""

    def __init__(self, cache: Path, keys: list[str], rows: int, seed: int = 0, draw_seed: Optional[int] = None,
                 reads: Optional[set] = None, values: bool = False):
        # pylint: disable=too-many-arguments, too-many-positional-arguments
        cache = Path(cache)
        meta = json.loads((cache / 'cache.json').read_text(encoding='utf-8'))
        names = meta['keys']
        missing = [k for k in keys if k not in names]
        if missing:
            raise SystemExit(f"--rehearse {cache}: no rows of {missing}")
        key_of = np.load(cache / 'key.npy')
        rng = np.random.default_rng(seed)
        per_key = max(1, rows // max(1, len(keys)))
        picked = []
        for key in keys:
            where = np.flatnonzero(key_of == names.index(key))
            picked.append(rng.choice(where, size=min(per_key, len(where)), replace=False))
        index = np.sort(np.concatenate(picked))
        self.keys = list(keys)
        # Each field as the cache stores it (``LONG_FIELDS`` too: uint8 or int16, widened to int64 only after the
        # draw, on the device): the same values, a quarter of the host memory and of the bytes a draw gathers.
        self.obs = {}
        self.value: Optional[torch.Tensor] = None
        if values and 'teacher_value' not in meta['fields']:
            raise SystemExit(f"--rehearse-value-coeff: {cache} holds no teacher values")
        for field in meta['fields']:
            if reads is not None and field.startswith('obs/') and field[4:] not in reads:
                continue
            if field == 'teacher_value' and not values:
                continue
            array = np.load(cache / f'{field.replace("/", "_")}.npy', mmap_mode='r')
            rows_of = torch.from_numpy(np.ascontiguousarray(array[index]))
            if field.startswith('obs/'):
                self.obs[field[4:]] = rows_of
            elif field == 'action_mask':
                self.masks = rows_of
            elif field == 'teacher_joint':
                self.joint = rows_of
            elif field == 'teacher_value':
                self.value = rows_of
        self.rows = len(index)
        self.generator = torch.Generator().manual_seed(seed if draw_seed is None else draw_seed)
        self.staged = flag(STAGED_ENV, True)
        self._buffers: Optional[dict] = None    # pinned host buffers of a draw (``_staged``)
        self._copied: Optional[torch.cuda.Event] = None
        self.table: Optional[torch.Tensor] = None       # the different grids, on the device (``number_grids``)
        self.placed: Optional[dict] = None      # where the rows are and why (``place``)
        self._tries: Optional[int] = 0          # updates that asked for the card; None: not asked again

    def number_grids(self, device):
        """From now on a draw holds its rows' grid numbers and the table of the different grids (``lean.once_each``)."""
        self.table, number = once_each(self.obs.pop('grid').to(device))
        self.obs[GRID_ROW] = number.cpu()

    def place(self, device) -> Optional[dict]:
        """Moves the rows into the GPU's memory once it has room for them and ``PLACE_MARGIN`` more; until then they
        stay in host memory, which is said once: the same draws either way, only slower. Called after every update: by
        the first one's end torch holds what an update needs, so the free memory is what is really left, and a card
        full of another job's tensors empties again. Returns ``placed``: whether they are on the card, their size and
        what was free in GB, the update it was settled after, and why not. None on the CPU."""
        if torch.device(device).type != 'cuda':
            return None
        if self._tries is None:
            return self.placed
        self._tries += 1
        size = sum(v.numel() * v.element_size() for v in self._tensors().values())
        free = torch.cuda.mem_get_info(device)[0]
        found = {'card': False, 'gb': round(size / 2 ** 30, 2), 'free_gb': round(free / 2 ** 30, 2),
                 'update': self._tries}
        if not flag(CARD_ENV, True):
            found['why'], self._tries = f"{CARD_ENV}=0", None
        elif size + PLACE_MARGIN > free:
            found['why'] = f"no room beside the {PLACE_MARGIN / 2 ** 30:g} GB kept free"
        else:
            try:
                self.obs, self.masks, self.joint, self.value = (
                    {k: v.to(device) for k, v in self.obs.items()}, self.masks.to(device), self.joint.to(device),
                    None if self.value is None else self.value.to(device))
                self._buffers, found['card'] = None, True
            except torch.OutOfMemoryError:      # another process was quicker, or this one's own cap is lower
                found['why'] = 'the card had no room for them after all'
            self._tries = None
        if self.placed is None and not found['card']:
            print(f"triforce: warning: the rehearsal's rows stay in host memory, so every update is slower: "
                  f"{found['why']} (they need {found['gb']} GB, {found['free_gb']} GB is free)", flush=True)
        elif self.placed is not None and found['card']:
            print(f"triforce: the rehearsal's rows are on the card since update {found['update']}", flush=True)
        if self.placed is None or found['card']:
            self.placed = found
        return self.placed

    def _tensors(self) -> dict:
        """Everything a draw gathers, by name."""
        return {**{f'obs/{k}': v for k, v in self.obs.items()}, 'masks': self.masks, 'joint': self.joint,
                **({} if self.value is None else {'value': self.value})}

    def sample(self, n: int, device) -> tuple[dict, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """(observations, masks, teacher joint log-probs as float32, teacher values or None: not kept) of ``n`` rows drawn
        with replacement."""
        pick = torch.randint(self.rows, (n,), generator=self.generator)
        device = torch.device(device)
        if self.placed is not None and self.placed['card']:
            pick = pick.to(device, non_blocking=True)
            rows = {k: v[pick] for k, v in self._tensors().items()}
        elif device.type == 'cuda' and self.staged:
            rows = self._staged(pick, device)
        else:
            rows = {k: v[pick].to(device) for k, v in self._tensors().items()}
        obs = {k[4:]: v for k, v in rows.items() if k.startswith('obs/')}
        obs = {k: v.long() if k in LONG_FIELDS else v for k, v in obs.items()}
        if self.table is not None:
            obs[GRID_TABLE] = self.table
        return obs, rows['masks'], rows['joint'].float(), rows.get('value')

    def _staged(self, pick: torch.Tensor, device) -> dict:
        """The draw ``pick`` gathered into pinned host buffers and copied to ``device`` asynchronously (Perf56,
        docs/performance.md "Where a lab training's time goes": a pageable copy a field a minibatch, of int64 grids
        widened on the host, took a quarter of a PPO update). The buffers are filled again only once the copies of
        the draw before them are done."""
        n = pick.shape[0]
        sources = self._tensors()
        if self._copied is not None:
            self._copied.synchronize()
        if self._buffers is None or self._buffers['joint'].shape[0] != n:
            self._buffers = {k: torch.empty((n, *v.shape[1:]), dtype=v.dtype, pin_memory=True)
                             for k, v in sources.items()}
        out = {}
        for key, source in sources.items():
            torch.index_select(source, 0, pick, out=self._buffers[key])
            out[key] = self._buffers[key].to(device, non_blocking=True)
        self._copied = torch.cuda.Event()
        self._copied.record()
        return out

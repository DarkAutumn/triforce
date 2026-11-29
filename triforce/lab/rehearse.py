"""Rehearsal: teacher-labelled rows of tasks a lab run does not roll out, so a network trained on some families keeps
playing the others (``python -m triforce.lab.train --rehearse CACHE``; docs/lab.md "Rehearsal").

The rows are a distillation cache (``scripts/experiments/r36_merge_distill.py cache``: one ``.npy`` a field, the
teachers' joint log-probs as float16, each row's key in ``key.npy``, the key names in ``cache.json``).  ``rows`` of
them, the same number from every key named, are read into host memory once; every PPO minibatch adds
``coeff`` · KL(teacher ‖ π_θ) on a sample of them as large as the minibatch (``ppo.PPO.rehearsal``)."""
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..nets.serve import flag

LONG_FIELDS = ('room_id', 'entity_types', 'grid')
# ``TRIFORCE_REHEARSE_STAGED=0``: a draw gathered and copied a field at a time from pageable memory (as before
# Perf56, but of the narrow fields the rows now keep, widened after the copy: not the old int64 host gather);
# else on the GPU one pinned buffer a field, copied asynchronously (``Rehearsal._staged``). The same rows, values and
# order either way.
STAGED_ENV = 'TRIFORCE_REHEARSE_STAGED'


class Rehearsal:
    """A fixed sample of a cache's rows for ``keys`` (drawn with ``seed``), drawn per minibatch (with ``draw_seed``,
    default ``seed``: a resumed run's draws go on fresh, its rows stay the run's)."""

    def __init__(self, cache: Path, keys: list[str], rows: int, seed: int = 0, draw_seed: Optional[int] = None):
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
        for field in meta['fields']:
            array = np.load(cache / f'{field.replace("/", "_")}.npy', mmap_mode='r')
            values = torch.from_numpy(np.ascontiguousarray(array[index]))
            if field.startswith('obs/'):
                self.obs[field[4:]] = values
            elif field == 'action_mask':
                self.masks = values
            elif field == 'teacher_joint':
                self.joint = values
        self.rows = len(index)
        self.generator = torch.Generator().manual_seed(seed if draw_seed is None else draw_seed)
        self.staged = flag(STAGED_ENV, True)
        self._buffers: Optional[dict] = None    # pinned host buffers of a draw (``_staged``)
        self._copied: Optional[torch.cuda.Event] = None

    def sample(self, n: int, device) -> tuple[dict, torch.Tensor, torch.Tensor]:
        """(observations, masks, teacher joint log-probs as float32) of ``n`` rows drawn with replacement."""
        pick = torch.randint(self.rows, (n,), generator=self.generator)
        device = torch.device(device)
        if device.type == 'cuda' and self.staged:
            obs, masks, joint = self._staged(pick, device)
        else:
            obs = {k: v[pick].to(device, non_blocking=True) for k, v in self.obs.items()}
            masks, joint = self.masks[pick].to(device), self.joint[pick].to(device)
        obs = {k: v.long() if k in LONG_FIELDS else v for k, v in obs.items()}
        return obs, masks, joint.float()

    def _staged(self, pick: torch.Tensor, device) -> tuple[dict, torch.Tensor, torch.Tensor]:
        """The draw ``pick`` gathered into pinned host buffers and copied to ``device`` asynchronously (Perf56,
        docs/performance.md "Where a lab training's time goes": a pageable copy a field a minibatch, of int64 grids
        widened on the host, took a quarter of a PPO update). The buffers are filled again only once the copies of
        the draw before them are done."""
        n = pick.shape[0]
        sources = {**{f'obs/{k}': v for k, v in self.obs.items()}, 'masks': self.masks, 'joint': self.joint}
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
        obs = {k[4:]: v for k, v in out.items() if k.startswith('obs/')}
        return obs, out['masks'], out['joint']

"""What a batch holds: how many different tile grids, live entity slots and legal kinds (``~/zelda/research/fast-update/measurements.md``): the saved rollouts'
rows, the rehearsal's rows, and random minibatches of each."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
CACHE = Path('/home/leculver/git/triforce-stage2-206/target/s2-206/data/cache2')


def ids(grids: np.ndarray) -> np.ndarray:
    flat = np.ascontiguousarray(grids.reshape(len(grids), -1).astype(np.uint8))
    return np.unique(flat.view(np.dtype((np.void, flat.shape[1]))).ravel(), return_inverse=True)[1].ravel()


def main():
    rng, out = np.random.default_rng(0), {}
    for n in (2, 3, 4):
        families = torch.load(ROOT / f'target/fu/r3c1/rollout{n}.pt', weights_only=False)
        rows = np.concatenate([f['tensors']['observation']['grid'][:, :-1].reshape(-1, 22, 32).numpy().astype(np.uint8)
                               for f in families])
        key = ids(rows)
        live = np.concatenate([(f['tensors']['observation']['entity_features'][:, :-1, :, 0] > 0).sum(-1).reshape(-1)
                               .numpy() for f in families])
        mask = np.concatenate([f['tensors']['masks'][:, :-1].reshape(-1, 143).numpy() for f in families])
        out[f'rollout {n}'] = {
            'live entity slots of 12, mean and most': [float(live.mean()), int(live.max())],
            'legal kinds of 11, mean': float(mask[:, :11].sum(-1).mean()),
'rows': len(key), 'different': int(key.max()) + 1,
                               'in a minibatch of 5,733': [len(np.unique(rng.permutation(key)[:5733])) for _ in range(5)]}
    pick = np.sort(rng.choice(np.load(CACHE / 'key.npy', mmap_mode='r').shape[0], 100_000, replace=False))
    key = ids(np.load(CACHE / 'obs_grid.npy', mmap_mode='r')[pick])
    out['rehearsal cache, 100,000 rows'] = {'different': int(key.max()) + 1, 'in a minibatch of 5,733': [
        len(np.unique(rng.permutation(key)[:5733])) for _ in range(5)]}
    print(json.dumps(out, indent=1))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

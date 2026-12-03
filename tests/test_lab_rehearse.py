"""Rehearsal (``lab.rehearse``): a draw through the pinned buffers (Perf56, docs/performance.md "Where a lab training's
time goes") is the plain draw, row for row and value for value."""
import json

import numpy as np
import pytest
import torch

from triforce.lab import rehearse
from triforce.lab.rehearse import LONG_FIELDS, Rehearsal

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")


def _cache(path, rows: int = 500):
    """A small distillation cache: the narrow dtypes a real one stores (int16 room, uint8 types and grid)."""
    rng = np.random.default_rng(3)
    data = {'obs/room_id': rng.integers(0, 300, (rows, 1)).astype(np.int16),
            'obs/entity_types': rng.integers(0, 200, (rows, 12)).astype(np.uint8),
            'obs/grid': rng.integers(0, 255, (rows, 22, 32)).astype(np.uint8),
            'obs/link': rng.standard_normal((rows, 93)).astype(np.float32),
            'action_mask': rng.random((rows, 143)) < 0.5,
            'teacher_joint': rng.standard_normal((rows, 352)).astype(np.float16)}
    path.mkdir()
    for field, values in data.items():
        np.save(path / f'{field.replace("/", "_")}.npy', values)
    np.save(path / 'key.npy', rng.integers(0, 2, rows).astype(np.uint8))
    (path / 'cache.json').write_text(json.dumps({'keys': ['a@d3first', 'b@d3first'], 'fields': list(data)}))
    return data


def _draws(cache, device, count: int = 4, n: int = 64, sizes=None, staged=None) -> list:
    """``count`` draws of ``n`` rows (``sizes``: one size a draw), with ``staged`` (a draw's flag; None: as made)."""
    rehearsal = Rehearsal(cache, ['a@d3first', 'b@d3first'], 300, seed=5)
    out = []
    for i, size in enumerate(sizes or [n] * count):
        if staged is not None:
            rehearsal.staged = staged[i]
        out.append(rehearsal.sample(size, device))
    return out


def _same(a, b):
    obs_a, masks_a, joint_a = a
    obs_b, masks_b, joint_b = b
    assert obs_a.keys() == obs_b.keys()
    for key in obs_a:
        assert obs_a[key].dtype == obs_b[key].dtype and torch.equal(obs_a[key].cpu(), obs_b[key].cpu()), key
    assert torch.equal(masks_a.cpu(), masks_b.cpu()) and torch.equal(joint_a.cpu(), joint_b.cpu())


def test_a_rehearsal_draw_widens_the_long_fields_and_keeps_the_rows(tmp_path):
    """The rows are kept as the cache stores them and widened after the draw: the long fields come out int64, the
    teacher's log-probs float32, the values the cache's rows'."""
    data = _cache(tmp_path / 'cache')
    rehearsal = Rehearsal(tmp_path / 'cache', ['a@d3first', 'b@d3first'], 300, seed=5)
    assert rehearsal.obs['grid'].dtype == torch.uint8
    obs, masks, joint = rehearsal.sample(32, 'cpu')
    for key in LONG_FIELDS:
        assert obs[key].dtype == torch.int64
    assert joint.dtype == torch.float32 and masks.dtype == torch.bool
    rows = {tuple(r) for r in data['obs/link'].tolist()}
    assert all(tuple(r) in rows for r in obs['link'].tolist())


@CUDA
def test_the_staged_rehearsal_draw_is_the_plain_one(tmp_path, monkeypatch):
    """On the GPU through the pinned buffers (default) or as before (``TRIFORCE_REHEARSE_STAGED=0``), and on the CPU:
    the same rows, in the same order, the same values and dtypes, draw after draw (the buffers reused)."""
    _cache(tmp_path / 'cache')
    staged = _draws(tmp_path / 'cache', 'cuda')
    monkeypatch.setenv(rehearse.STAGED_ENV, '0')
    plain = _draws(tmp_path / 'cache', 'cuda')
    on_cpu = _draws(tmp_path / 'cache', 'cpu')
    for a, b, c in zip(staged, plain, on_cpu):
        _same(a, b)
        _same(a, c)
    assert all(v.is_cuda for v in staged[0][0].values())


@CUDA
def test_a_staged_draw_of_another_size_or_after_a_plain_one_is_the_plain_one(tmp_path):
    """The pinned buffers replaced when a draw's size changes, and the staged and plain draws taking turns (the
    review's gaps): draw for draw the CPU's."""
    _cache(tmp_path / 'cache')
    sizes = [64, 32, 32, 100, 64, 64]
    turns = [True, True, False, True, False, True]
    on_gpu = _draws(tmp_path / 'cache', 'cuda', sizes=sizes, staged=turns)
    on_cpu = _draws(tmp_path / 'cache', 'cpu', sizes=sizes)
    for a, b in zip(on_gpu, on_cpu):
        _same(a, b)


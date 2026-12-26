"""A process's own graphics memory (``triforce.gpu``) on the real card: held to its budget whatever else is there, sizes
taken from the budget, and an allocation past it told from a card that others filled."""

import os
import subprocess
import sys

import pytest
import torch

from triforce import gpu

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA')
HOLDS = r'''
import torch
from triforce import gpu
limit = gpu.hold()
assert limit == (1024 - gpu.CONTEXT_MB) * gpu.MB == gpu.room('cuda')
kept = torch.zeros(200 * gpu.MB, dtype=torch.uint8, device='cuda')
gone = torch.zeros(100 * gpu.MB, dtype=torch.uint8, device='cuda')
del gone
assert gpu.room('cuda') == limit - 300 * gpu.MB and gpu.share_free('cuda') == limit - 200 * gpu.MB
torch.ones(300 * gpu.MB // 2, dtype=torch.uint8, device='cuda')         # its cache is given back before it fails
try:
    torch.zeros(250 * gpu.MB, dtype=torch.uint8, device='cuda')
except torch.OutOfMemoryError as error:
    wrapped = RuntimeError('the update failed')
    wrapped.__cause__ = error
    print(gpu.over_budget(wrapped), gpu.over_budget(ValueError('x')))
    torch.cuda.mem_get_info = lambda: (10 * gpu.MB, 0)                  # the card itself is full
    print(gpu.over_budget(error))
used = gpu.read_card().held([__import__('os').getpid()])
assert used <= 1024, used
'''


@CUDA
def test_a_process_holds_itself_to_its_budget_and_says_when_it_needed_more():
    done = subprocess.run([sys.executable, '-c', HOLDS], capture_output=True, text=True, check=False,
                          env={**os.environ, gpu.BUDGET_ENV: '1024'})
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ['asked for 1.0 GB, needed more None', 'None']


@CUDA
def test_a_budget_under_what_cuda_itself_takes_is_refused(monkeypatch):
    monkeypatch.setenv(gpu.BUDGET_ENV, '600')
    with pytest.raises(ValueError, match='CUDA alone takes 0.6 GB'):
        gpu.hold()


def test_without_a_budget_a_process_has_the_whole_card(monkeypatch):
    monkeypatch.delenv(gpu.BUDGET_ENV, raising=False)
    assert gpu.hold() is None and gpu.over_budget(RuntimeError('CUDA out of memory. Tried to')) is None

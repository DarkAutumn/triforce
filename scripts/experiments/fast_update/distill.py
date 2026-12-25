"""Where a step of the stage-2 student's imitation goes (``r36_merge_distill.py train``): its host gather and copy alone,
its step alone on a batch already on the card, and both as it runs them (docs: ~/zelda/research/fast-update/
measurements.md). The recipe of ``gen7-one/c1-768`` (its cache, its batch of 4,096, its losses)."""
# pylint: disable=missing-function-docstring, protected-access
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts/experiments')]

import numpy as np  # noqa: E402  pylint: disable=wrong-import-position
import torch  # noqa: E402  pylint: disable=wrong-import-position
import r36_merge_distill as distill  # noqa: E402  pylint: disable=wrong-import-position
from triforce import jobs, registry  # noqa: E402  pylint: disable=wrong-import-position
from triforce.lab.auxiliary import AuxLoss, aux_loss  # noqa: E402  pylint: disable=wrong-import-position
from triforce.ppo import joint_kl  # noqa: E402  pylint: disable=wrong-import-position

CACHE = Path('/home/leculver/git/triforce-stage2-206/target/s2-206/data/cache2')
BATCH, STEPS = 4096, 60


def sync() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def main() -> int:
    jobs.require_job()
    data = distill.Data(CACHE, mmap=True)
    network = registry.load_model(Path.home() / 'triforce-shared/runs/gen7-one/c1-768/ckpt.pt')[0].cuda().train()
    optimizer = torch.optim.Adam(network.parameters(), lr=3e-4)
    losses = [AuxLoss.parse('hit=hit:0.5')]
    order = np.random.default_rng(1).permutation(data.key.shape[0])[:BATCH * STEPS]

    def step(item):
        obs, mask, joint, value, labels, weight = item
        student, student_value, aux = distill.forward(network, obs, mask)
        loss = joint_kl(joint, student, weight) + 0.02 * 0.5 * (student_value - value).pow(2).mean()
        loss = loss + aux_loss(losses, aux, labels, slice(None))[0]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        return float(loss.detach())

    out: dict = {'load': os.getloadavg()[0]}
    for item in distill.prefetch(data, order, BATCH, 'cuda', True):     # the rows into the page cache, the card warm
        step(item)
    began = sync()
    for begin in range(0, len(order), BATCH):
        part = np.sort(order[begin:begin + BATCH])
        data.batch(part, 'cuda')
        data.labels(part, 'cuda')
    out['gather_and_copy_ms'] = 1000 * (sync() - began) / STEPS
    began = sync()
    for _ in range(STEPS):
        step(item)
    out['step_ms'] = 1000 * (sync() - began) / STEPS
    began = sync()
    for item in distill.prefetch(data, order, BATCH, 'cuda', True):
        step(item)
    out['as_it_runs_ms'] = 1000 * (sync() - began) / STEPS
    out['load_end'] = os.getloadavg()[0]
    path = Path.home() / 'zelda/research/fast-update/raw/distill.json'
    path.write_text(json.dumps(out, indent=1), encoding='utf-8')
    print(json.dumps(out), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

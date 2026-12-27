"""Perf56 (Nov 28): a PPO arm's update alone, timed and profiled (docs/performance.md "Where a lab training's time
goes"). The network of a run (default the PPO arms' load, ``gen1-one/ppo-d9-a8-free3``) updates on 16,380 rows of a
distillation cache standing in for a rollout (the cache's observations, masks, actions, teacher log-probs and hit
labels; random advantages and returns), as a PPO arm's does: the teacher term at 1, rehearsal at 3 from 300,000 rows
of 25 keys of the same cache, the hit head at 0.5, every one of the 10 epochs x 4 minibatches (no KL stop, so every
arm does the same work). Arms (``--arms``, run alternately ``--repeats`` times, a fresh network and optimizer each):
``new`` (this tree), ``old`` (``TRIFORCE_PPO_SHARED_HEADS=0 TRIFORCE_REHEARSE_STAGED=0``), ``noshare``, ``nostage``,
``tf32`` (``torch.backends.cuda.matmul.allow_tf32``: changes the floats). ``--profile`` adds one torch-profiled update
of each arm: the top operators by CUDA and by CPU time.

    triforce job run ... -- .venv/bin/python scripts/experiments/p56_learner.py [--repeats 3] [--profile]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from triforce import _native, jobs, registry  # noqa: E402  pylint: disable=wrong-import-position
from triforce.lab.auxiliary import AuxLoss  # noqa: E402  pylint: disable=wrong-import-position
from triforce.lab.rehearse import STAGED_ENV, Rehearsal  # noqa: E402  pylint: disable=wrong-import-position
from triforce.ppo import PPO, PPOConfig, SHARED_HEADS_ENV  # noqa: E402  pylint: disable=wrong-import-position

CACHE = Path('/home/leculver/git/triforce-stage52/target/s52/data/cache2')
NETWORK = Path.home() / 'triforce-shared/runs/gen1-one/ppo-d9-a8-free3/ckpt.pt'
ROWS = 16380
LONG = ('room_id', 'entity_types', 'grid')
ARMS = {'new': {}, 'old': {SHARED_HEADS_ENV: '0', STAGED_ENV: '0'}, 'noshare': {SHARED_HEADS_ENV: '0'},
        'nostage': {STAGED_ENV: '0'}, 'tf32': {}}


class Batch:
    """A readied rollout's stand-in (``PPO.optimize`` reads ``flatten`` and ``rows``)."""

    def __init__(self, arrays: dict):
        self.arrays, self.rows = arrays, ROWS

    def flatten(self, device) -> dict:
        def move(value):
            return {k: move(v) for k, v in value.items()} if isinstance(value, dict) else value.to(device)
        return move(self.arrays)


def rollout_rows(seed: int = 7) -> dict:
    meta = json.loads((CACHE / 'cache.json').read_text(encoding='utf-8'))
    total = np.load(CACHE / 'key.npy', mmap_mode='r').shape[0]
    index = np.sort(np.random.default_rng(seed).choice(total, ROWS, replace=False))

    def field(name):
        return torch.from_numpy(np.ascontiguousarray(np.load(CACHE / f'{name.replace("/", "_")}.npy',
                                                             mmap_mode='r')[index]))
    obs = {}
    for name in meta['fields']:
        if name.startswith('obs/'):
            value = field(name)
            obs[name[4:]] = value.long() if name[4:] in LONG else value
    gen = torch.Generator().manual_seed(seed)
    batch = {'obs': obs, 'masks': field('action_mask'), 'actions': field('action').long(),
             'teacher_joint': field('teacher_joint').float(), 'health_lost': field('health_lost').float(),
             'blocked': field('blocked'), 'hits': field('hits'), 'beam_lined': field('beam_lined'),
             'tried_actions': field('tried_actions').long(), 'tried_lost': field('tried_lost').long(),
             'tried_blocked': field('tried_blocked').long(),
             'logprobs': -torch.rand(ROWS, generator=gen) * 3, 'values': torch.randn(ROWS, generator=gen),
             'advantages': torch.randn(ROWS, generator=gen), 'returns': torch.randn(ROWS, generator=gen),
             'frames': torch.full((ROWS,), 12.0)}
    batch['teacher_value'] = torch.randn(ROWS, generator=gen)
    for name in ('calm', 'progress', 'waste'):
        batch[name] = torch.zeros(ROWS)
    return batch


_REHEARSALS: dict = {}


def arm_ppo(arm: str, rehearse_keys: list) -> tuple:
    for key in (SHARED_HEADS_ENV, STAGED_ENV):
        os.environ.pop(key, None)
    os.environ.update(ARMS[arm])
    torch.backends.cuda.matmul.allow_tf32 = arm == 'tf32'
    network = registry.load_model(NETWORK)[0].to('cuda')
    ppo = PPO(PPOConfig(target_steps=ROWS, num_epochs=10, minibatches=4, target_kl=None, kl_rollback=None,
                        vf_coeff=0.05), device='cuda')
    ppo.teacher_coeff = 1.0
    ppo.aux_losses = [AuxLoss.parse('hit=hit:0.5')]
    staged = ARMS[arm].get(STAGED_ENV) != '0'
    if staged not in _REHEARSALS:       # the rows read once a kind (the staged flag is read when it is made)
        _REHEARSALS[staged] = Rehearsal(CACHE, rehearse_keys, 300_000, seed=2)
    ppo.rehearsal = _REHEARSALS[staged]
    ppo.rehearsal.generator.manual_seed(2)     # every arm draws the same rows
    ppo.rehearsal_coeff = 3.0
    return network, ppo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    parser.add_argument('--arms', default='old,new,noshare,nostage,tf32')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--out', default=str(ROOT / 'target/p56/learner.json'))
    parser.add_argument('--serve-seconds', type=float, default=60.0,
                        help="the serving measurement's seconds a case (0: none)")
    args = parser.parse_args()
    jobs.require_job()
    arms = args.arms.split(',')
    batch = Batch(rollout_rows())
    names = json.loads((CACHE / 'cache.json').read_text(encoding='utf-8'))['keys']
    rehearse_keys = names[:25]
    times: dict = {arm: [] for arm in arms}
    profiles = {}
    for repeat in range(args.repeats):
        for arm in arms:
            network, ppo = arm_ppo(arm, rehearse_keys)
            ppo.optimize(network, batch)      # warm-up: allocations, cuBLAS handles
            torch.cuda.synchronize()
            began = time.perf_counter()
            stats = ppo.optimize(network, batch)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - began
            times[arm].append(seconds)
            print(f"{arm} r{repeat}: {seconds:.2f} s ({stats['losses/updates']:.0f} minibatches, teacher_kl "
                  f"{stats['losses/teacher_kl']:.4f}, rehearse_kl {stats['losses/rehearse_kl']:.4f}), load "
                  f"{os.getloadavg()[0]:.1f}", flush=True)
            jobs.progress(repeat * len(arms) + arms.index(arm) + 1, args.repeats * len(arms), 'updates')
            if args.profile and repeat == 0:
                from torch.profiler import ProfilerActivity, profile  # pylint: disable=import-outside-toplevel
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    ppo.optimize(network, batch)
                    torch.cuda.synchronize()
                averages = prof.key_averages()
                profiles[arm] = {
                    'cuda': averages.table(sort_by='self_cuda_time_total', row_limit=25, max_name_column_width=60),
                    'cpu': averages.table(sort_by='self_cpu_time_total', row_limit=25, max_name_column_width=60)}
                print(profiles[arm]['cuda'], flush=True)
                print(profiles[arm]['cpu'], flush=True)
            del network, ppo
            torch.cuda.empty_cache()
    summary = {arm: {'median_seconds': float(np.median(v)), 'seconds': v} for arm, v in times.items()}
    serving = serve_beside_learner(batch, rehearse_keys, args.serve_seconds) if args.serve_seconds else {}
    print(json.dumps({'update': summary, 'serving': serving}, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({'summary': summary, 'serving': serving, 'profiles': profiles}, indent=1),
                              encoding='utf-8')
    return 0


def serve_beside_learner(batch: Batch, rehearse_keys: list, seconds: float, rows: int = 6) -> dict:
    """The served network's answers (``Server.launch`` and ``land``, CUDA graphs as in a lab training) to batches of ``rows``
    cache observations, one after another on a thread for ``seconds``, alone and beside the update running on the
    main thread (the GIL and the GPU shared, as in a training): the answers' median and 90th-percentile milliseconds
    and the update's seconds."""
    import threading  # pylint: disable=import-outside-toplevel
    from triforce.nets import serve  # pylint: disable=import-outside-toplevel
    serve.learner_process(graphs=True)
    obs = {k: v[:rows].numpy() for k, v in batch.arrays['obs'].items()}
    obs['action_mask'] = batch.arrays['masks'][:rows].numpy()

    class Request:
        model, slot, job, step, bootstrap = 0, list(range(rows)), list(range(rows)), [0] * rows, [False] * rows

        def __len__(self):
            return rows

    class Queue:
        native = _native.ExternalQueue()
        logits_size, row_bytes, packed = native.logits_size, native.row_bytes, native.packed

        def answer(self, batch, answers):
            pass

        def policy(self, index, weights, wand=None):
            return index

    out = {}
    network, ppo = arm_ppo('new', rehearse_keys)
    server = serve.Server(device='cuda')
    server.queue = Queue()
    server._start = lambda: None     # pylint: disable=protected-access
    server.serve_copy(network, key='student')
    flight = server._flights()[-1]   # pylint: disable=protected-access
    for name, _, dtype, at in Queue.packed:
        row = np.ascontiguousarray(obs[name].reshape(rows, -1).astype(dtype)).view(np.uint8)
        flight.taking[:rows, at:at + row.shape[1]] = row
    server.land(server.launch(Request(), flight))        # the capture, while nothing else uses the GPU
    for case in ('alone', 'beside the update'):
        latencies, stop = [], threading.Event()

        def ask():
            while not stop.is_set():
                began = time.perf_counter()
                server.land(server.launch(Request(), flight))
                latencies.append(time.perf_counter() - began)
        thread = threading.Thread(target=ask)
        thread.start()
        updates = []
        began = time.perf_counter()
        while time.perf_counter() - began < seconds:
            if case == 'alone':
                time.sleep(0.5)
                continue
            start = time.perf_counter()
            ppo.optimize(network, batch)
            torch.cuda.synchronize()
            updates.append(time.perf_counter() - start)
        stop.set()
        thread.join()
        ms = np.array(latencies[5:]) * 1000
        out[case] = {'answers': len(ms), 'median_ms': round(float(np.median(ms)), 3),
                     'p90_ms': round(float(np.percentile(ms, 90)), 3),
                     'update_seconds': [round(u, 2) for u in updates], 'load': round(os.getloadavg()[0], 1)}
        print(f"serving, {case}: {out[case]}", flush=True)
    return out


if __name__ == '__main__':
    raise SystemExit(main())

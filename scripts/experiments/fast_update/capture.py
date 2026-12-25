"""Save real updates of a real PPO arm, to replay them (docs: ~/zelda/research/fast-update/measurements.md).

Runs ``triforce.lab.train`` with the recorded command line of a finished store run (its tasks, teachers, rehearsal, seed
and the weights it started from) for a few iterations into a scratch models folder (never the store), and saves what
each PPO update consumed: every family's raw rollout buffer and episode events as the pool wrote them (before
``ready``), the network, the optimizer, the random generators and the update's own statistics.

    triforce job run ... -- .venv/bin/python scripts/experiments/fast_update/capture.py --run gen7-one/r3c1-s1 \\
        --iterations 4 --out target/fu/r3c1

``--insitu``: save nothing; time the real loop's parts beside its rollout instead (no synchronisation added), sample
the card's utilisation, and trace update ``--trace-update`` with the torch profiler.
"""
import argparse
import ctypes
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402  pylint: disable=wrong-import-position

from triforce import jobs  # noqa: E402  pylint: disable=wrong-import-position
from triforce import ppo as ppo_module  # noqa: E402  pylint: disable=wrong-import-position
from triforce.lab import collect, train  # noqa: E402  pylint: disable=wrong-import-position
from triforce.rollout_buffer import RolloutBuffer  # noqa: E402  pylint: disable=wrong-import-position

STORE = Path.home() / 'triforce-shared/runs'
DROPPED = {'--team': 1, '--same-recipe-as': 1, '--except': 1, '--name': 1, '--run-id': 1, '--iterations': 1,
           '--checkpoint-every': 1, '--load': 1}


def recipe(run: str, iterations: int, models: Path, load: str | None = None, weights=None) -> list[str]:
    """The run's command line, into ``models`` instead of the store; from the weights it started from, or from the
    run ``load`` (a teacher trained from scratch: its own finished weights play and learn as it did late); ``weights``:
    other teacher weights (``KEY=W``) in place of its own."""
    record = json.loads((STORE / run / 'run.json').read_text(encoding='utf-8'))
    given, out, i = record['command'][3:], [], 0
    load = load or given[given.index('--load') + 1]
    while i < len(given):
        if given[i] == '--teacher-weight' and weights:
            i += 1
            while i < len(given) and not given[i].startswith('--'):
                i += 1
        elif given[i] in DROPPED:
            i += 1 + DROPPED[given[i]]
        else:
            out.append(given[i])
            i += 1
    return ['--name', 'fu', '--run-id', time.strftime('%H%M%S'), '--models-dir', str(models), '--load',
            str(STORE / load / 'ckpt.pt'), '--iterations', str(iterations)] + out + (
                ['--teacher-weight', *weights] if weights else [])


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu(v) for v in value)
    return value


def capture(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    count = {'take': 0, 'update': 0}
    take, optimize = collect.MultiCollector.take, ppo_module.PPO.optimize

    def saving_take(self):
        take(self)
        count['take'] += 1
        families = []
        for family, collector in zip(self.families, self.collectors):
            buffer = collector.buffer
            families.append({'key': family.key, 'envs': family.envs, 'budget': family.config.max_steps,
                             'obs_spec': dict(collector.pool.obs_spec), 'memory_length': buffer.memory_length,
                             'tried': buffer.tried, 'episodes': collector.episodes,
                             'tensors': {k: v for k, v in vars(buffer).items()
                                         if isinstance(v, (torch.Tensor, dict))}})
        torch.save(families, out / f'rollout{count["take"]}.pt')

    def saving_optimize(self, network, buffer):
        count['update'] += 1
        n = count['update']
        torch.save({'network': cpu(network.state_dict()), 'model_config': network.config.to_dict(),
                    'optimizer': cpu(self.setup_optimizer(network).state_dict()), 'config': self.config.to_dict(),
                    'rng_cpu': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state(),
                    'rehearsal_rng': None if self.rehearsal is None else self.rehearsal.generator.get_state(),
                    'teacher_coeff': self.teacher_coeff, 'demo_weights': self.demo_weights,
                    'demo_accuracy_draws': self._demo_accuracy_draws},  # pylint: disable=protected-access
                   out / f'before{n}.pt')
        began = time.perf_counter()
        stats = optimize(self, network, buffer)
        torch.cuda.synchronize()
        torch.save({'network': cpu(network.state_dict()), 'stats': stats, 'seconds': time.perf_counter() - began},
                   out / f'after{n}.pt')
        return stats

    collect.MultiCollector.take = saving_take
    ppo_module.PPO.optimize = saving_optimize


class Card:
    """The card's utilisation, power, clock and temperature, read from NVML (no package here has it)."""

    class Rates(ctypes.Structure):
        _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]

    def __init__(self):
        self.nvml = ctypes.CDLL('libnvidia-ml.so.1')
        self.nvml.nvmlInit_v2()
        self.handle = ctypes.c_void_p()
        self.nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle))

    def read(self) -> tuple:
        rates, watts, mhz = self.Rates(), ctypes.c_uint(), ctypes.c_uint()
        self.nvml.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(rates))
        self.nvml.nvmlDeviceGetPowerUsage(self.handle, ctypes.byref(watts))
        self.nvml.nvmlDeviceGetClockInfo(self.handle, 0, ctypes.byref(mhz))
        return rates.gpu, rates.memory, watts.value / 1000, mhz.value


def threads() -> dict:
    """This process's threads by name: how many, their seconds running and their seconds waiting for a CPU."""
    out: dict = {}
    for task in Path('/proc/self/task').iterdir():
        try:
            name = (task / 'comm').read_text(encoding='utf-8').strip()
            run, wait, _ = (task / 'schedstat').read_text(encoding='utf-8').split()
        except (OSError, ValueError):
            continue
        name = 'learner' if task.name == str(os.getpid()) else ''.join(c for c in name if not c.isdigit())
        row = out.setdefault(name, [0, 0.0, 0.0])
        row[0] += 1
        row[1] += int(run) / 1e9
        row[2] += int(wait) / 1e9
    return out


def queued() -> float:
    """The calling thread's seconds of waiting for a CPU."""
    return int(Path('/proc/thread-self/schedstat').read_text(encoding='utf-8').split()[1]) / 1e9


class Clock:
    """Named calls of the learner's thread, an iteration at a time: wall seconds, its own CPU seconds, its seconds
    waiting for a CPU, and the calls."""

    def __init__(self):
        self.rows, self.now = [], {}

    def wrap(self, owner, name, label):
        inner = getattr(owner, name)

        def timed(*args, **kwargs):
            if threading.current_thread() is not threading.main_thread():
                return inner(*args, **kwargs)
            wall, own, wait = time.perf_counter(), time.thread_time(), queued()
            try:
                return inner(*args, **kwargs)
            finally:
                seconds = self.now.setdefault(label, [0.0, 0.0, 0.0, 0])
                seconds[0] += time.perf_counter() - wall
                seconds[1] += time.thread_time() - own
                seconds[2] += queued() - wait
                seconds[3] += 1
        setattr(owner, name, timed)


def insitu(out: Path, trace_update: int):
    out.mkdir(parents=True, exist_ok=True)
    clock = Clock()
    optimize = ppo_module.PPO.optimize
    count = {'n': 0}

    def traced(self, network, buffer):
        count['n'] += 1
        if count['n'] != trace_update:
            return optimize(self, network, buffer)
        from torch.profiler import ProfilerActivity, profile  # pylint: disable=import-outside-toplevel
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            stats = optimize(self, network, buffer)
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(out / 'insitu.trace.json.gz'))
        return stats

    ppo_module.PPO.optimize = traced
    clock.wrap(collect.MultiCollector, 'take', 'take')
    clock.wrap(collect.MultiCollector, 'start', 'start')
    clock.wrap(collect.MultiCollector, 'ready', 'ready')
    clock.wrap(RolloutBuffer, 'recompute', 'ready.recompute')
    clock.wrap(RolloutBuffer, 'compute_returns', 'ready.returns')
    clock.wrap(collect.Teachers, 'label', 'ready.teacher_labels')
    clock.wrap(ppo_module.PPO, 'optimize', 'optimize')
    clock.wrap(collect.BufferSet, 'flatten', 'optimize.flatten')
    clock.wrap(ppo_module, 'held_out', 'optimize.held_out')
    clock.wrap(ppo_module, 'minibatch_forward', 'optimize.forward')
    clock.wrap(train.Rehearsal, 'sample', 'optimize.rehearse_draw')
    clock.wrap(ppo_module, 'demo_log_prob', 'optimize.demo_forward')
    clock.wrap(ppo_module.PPO, '_demo_accuracy', 'optimize.demo_accuracy')
    clock.wrap(ppo_module, 'aux_loss', 'optimize.aux_loss')
    clock.wrap(torch.Tensor, 'backward', 'optimize.backward')
    clock.wrap(torch.optim.Adam, 'step', 'optimize.adam')
    clock.wrap(ppo_module.nn.utils, 'clip_grad_norm_', 'optimize.clip')
    clock.wrap(collect.MultiCollector, 'family_metrics', 'callback.family_metrics')
    clock.wrap(train.MetricsLogger, 'log', 'callback.log')
    clock.wrap(train.registry, 'save_checkpoint', 'callback.save')
    progress = train.RunLog.progress
    samples: list = []
    card = Card()
    stop = threading.Event()

    def watch():
        while not stop.wait(0.02):
            samples.append((time.perf_counter(), *card.read()))

    threading.Thread(target=watch, daemon=True).start()
    mark = {'t': time.perf_counter(), 'threads': threads()}

    def ended(self, iteration, *args, **kwargs):
        progress(self, iteration, *args, **kwargs)
        now = time.perf_counter()
        metrics = args[3]
        window = [s for s in samples if s[0] >= mark['t']]
        before, after = mark['threads'], threads()
        clock.rows.append({'iteration': iteration, 'wall': now - mark['t'], 'load': os.getloadavg()[0],
                           'updates': metrics['losses/updates'], 'rollout': metrics['charts/rollout_seconds'],
                           'serve_busy': metrics.get('charts/serve_busy'),
                           'cpu': metrics.get('charts/cpu_seconds'),
                           'gpu_util': sum(s[1] for s in window) / max(1, len(window)),
                           'gpu_watts': sum(s[3] for s in window) / max(1, len(window)),
                           'gpu_mhz': sum(s[4] for s in window) / max(1, len(window)),
                           'threads': {k: [n, run - before.get(k, [0, 0, 0])[1], wait - before.get(k, [0, 0, 0])[2]]
                                       for k, (n, run, wait) in after.items()},
                           'parts': clock.now})
        (out / 'insitu.json').write_text(json.dumps(clock.rows, indent=1), encoding='utf-8')
        clock.now, mark['t'], mark['threads'] = {}, now, after

    train.RunLog.progress = ended


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    parser.add_argument('--run', default='gen7-one/r3c1-s1')
    parser.add_argument('--iterations', type=int, default=4)
    parser.add_argument('--out', type=Path, default=ROOT / 'target/fu/r3c1')
    parser.add_argument('--insitu', action='store_true')
    parser.add_argument('--load', default=None, help="a store run to start from instead of the recorded --load")
    parser.add_argument('--teacher-weight', nargs='*', default=None, metavar='KEY=W', help="in place of the run's own")
    parser.add_argument('--trace-update', type=int, default=0)
    args = parser.parse_args()
    jobs.require_job()
    os.environ.pop('TRIFORCE_TEAM', None)
    if args.insitu:
        insitu(args.out, args.trace_update)
    else:
        capture(args.out)
    command = recipe(args.run, args.iterations, args.out / 'models', args.load, args.teacher_weight)
    print(' '.join(command), flush=True)
    train.main(command + ['--logs-dir', str(args.out / 'logs')])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""Replay a saved PPO update (``capture.py``) and measure it: ``--what`` names the measurements, the results go into
``--out``/<what>.json (docs: ~/zelda/research/fast-update/measurements.md). Nothing here changes the training code:
``base`` and ``repeat`` call it as it is; ``parts`` and ``terms`` hold a copy of its minibatch loop, checked against it.
"""
# pylint: disable=too-many-locals, too-many-statements, protected-access, missing-function-docstring
import argparse
import copy
import gzip
import json
import os
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402  pylint: disable=wrong-import-position
from torch import nn  # noqa: E402  pylint: disable=wrong-import-position

from triforce import jobs, lean, nets  # noqa: E402  pylint: disable=wrong-import-position
from triforce.demos import load_demos  # noqa: E402  pylint: disable=wrong-import-position
from triforce.lab.auxiliary import JUDGED, AuxLoss, aux_loss, held_out  # noqa: E402  pylint: disable=wrong-import-position
from triforce.lab.collect import BufferSet, MultiCollector, Teachers  # noqa: E402  pylint: disable=wrong-import-position
from triforce.lab.recipe import network_reads  # noqa: E402  pylint: disable=wrong-import-position
from triforce.lab.rehearse import Rehearsal  # noqa: E402  pylint: disable=wrong-import-position
from triforce.model import NOISE_SIZE  # noqa: E402  pylint: disable=wrong-import-position
from triforce.nets.base import factored_evaluate  # noqa: E402  pylint: disable=wrong-import-position
from triforce.metrics import RolloutMetrics  # noqa: E402  pylint: disable=wrong-import-position
from triforce.ppo import PPO, Collector, PPOConfig, joint_kl, minibatch_forward  # noqa: E402  pylint: disable=wrong-import-position



class Saved:
    """A captured run: its recipe's PPO around any of its saved updates, at the lean update's ``level``."""

    def __init__(self, folder: Path, level: int = 0):
        self.folder, self.level = folder, level
        record, = (folder / 'models/fu').glob('*/run.json')
        self.args = json.loads(record.read_text(encoding='utf-8'))['args']
        self.rehearsal = None
        self.teachers = None
        self.demos = None
        self.loaded: dict = {}

    def load(self, name: str) -> dict:
        if name not in self.loaded:
            self.loaded[name] = torch.load(self.folder / f'{name}.pt', weights_only=False)
        return self.loaded[name]

    def collector(self, n: int) -> MultiCollector:
        """The run's collector as it was after ``take`` ``n`` (its trackers fresh)."""
        out = object.__new__(MultiCollector)
        out.collectors, out.keys, out.lean, out.serve_stats = [], [], self.level, {}
        for family in self.load(f'rollout{n}'):
            pool = SimpleNamespace(num_envs=family['envs'], obs_spec=family['obs_spec'])
            c = Collector(pool, family['memory_length'], 0.99, 0.95, budget=family['budget'],
                          tried={'candidates': family['tried']}, pinned=self.level > 0)
            for name, value in family['tensors'].items():
                stored = getattr(c._buffers[1], name)
                if isinstance(value, dict):
                    for key, part in value.items():
                        stored[key].copy_(part)
                else:
                    stored.copy_(value)
            c.buffer, c.episodes = c._buffers[1], family['episodes']
            out.collectors.append(c)
            out.keys.append(family['key'])
        given = dict(item.split('=', 1) for item in self.args['teacher'])
        if self.teachers is None and given:
            weights = {k: float(w) for k, _, w in (i.partition('=') for i in self.args['teacher_weight'])}
            self.teachers = Teachers(out.keys, 'cuda', None, given, weights, self.args['state_route'])
        out.teachers = self.teachers
        networks = [self.network(n)] + ([] if self.teachers is None else [
            self.teachers.networks[key] for key in out.keys if self.teachers.weights[key]])
        out.reads = frozenset().union(*(network_reads(network) for network in networks))
        out.keep_aux = tuple(sorted({s.output for s in self.losses() if s.target in JUDGED}))
        return out

    def losses(self) -> list:
        return [AuxLoss.parse(text) for text in self.args['aux']]

    def network(self, n: int):
        saved = self.load(f'before{n}')
        network = nets.build(saved['model_config']).to('cuda')
        network.load_state_dict(saved['network'])
        network.link_only = self.level >= 2
        return network

    def ppo(self, n: int):
        """(PPO, network) as before update ``n``, the random generators set."""
        saved, network = self.load(f'before{n}'), self.network(n)
        ppo = PPO(PPOConfig(**saved['config']), device='cuda', optimizer_state=copy.deepcopy(saved['optimizer']))
        ppo.teacher_coeff, ppo.lean, ppo.aux_losses = saved['teacher_coeff'], self.level, self.losses()
        if self.rehearsal is None and self.args['rehearse']:
            self.rehearsal = Rehearsal(Path(self.args['rehearse']), self.args['rehearse_keys'],
                                       self.args['rehearse_rows'], seed=self.args['seed'] or 0,
                                       reads=network_reads(network) if self.level else None)
            if self.level >= 2:
                self.rehearsal.number_grids('cuda')
        ppo.rehearsal, ppo.rehearsal_coeff = self.rehearsal, self.args['rehearse_coeff']
        if self.args['demos']:
            if self.demos is None:
                ppo.demo_batch, ppo.demo_weights = load_demos(self.args['demos']), saved['demo_weights']
                ppo._demo_rows(1)
                self.demos = ppo.demo_batch, ppo._demo_placed, ppo._demo_weights_placed
            ppo.demo_batch, ppo._demo_placed, ppo._demo_weights_placed = self.demos
            ppo._demo_accuracy_draws = saved['demo_accuracy_draws']
        ppo.setup_optimizer(network)
        self.seed(n)
        return ppo, network

    def seed(self, n: int):
        saved = self.load(f'before{n}')
        torch.set_rng_state(saved['rng_cpu'])
        torch.cuda.set_rng_state(saved['rng_cuda'])
        if self.rehearsal is not None:
            self.rehearsal.generator.set_state(saved['rehearsal_rng'])

    def run(self, n: int) -> dict:
        """Update ``n`` from its rollout: the weights, Adam's state, the statistics and the seconds."""
        collector = self.collector(n)
        ppo, network = self.ppo(n)
        began = sync()
        collector.ready(network, torch.device('cuda'))
        readied = sync()
        self.seed(n)
        stats = ppo.optimize(network, collector.buffer)
        return {'ready': readied - began, 'optimize': sync() - readied, 'stats': stats,
                'weights': {k: v.clone() for k, v in network.state_dict().items()},
                'adam': {f'{i}.{k}': v for i, state in ppo.optimizer.state_dict()['state'].items()
                         for k, v in state.items()},
                'returns': torch.cat([c.buffer.returns.reshape(-1) for c in collector.collectors])}


def sync() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def difference(a: dict, b: dict, start: dict) -> dict:
    """Two results of one update: |a - b| against the update's own size |a - start|."""
    def norm(x, y):
        return float(torch.sqrt(sum(((x[k].double().cpu() - y[k].double().cpu()) ** 2).sum() for k in x)))
    gap, size = norm(a, b), norm(a, start)
    return {'equal_bits': all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a), 'gap_l2': gap, 'update_l2': size,
            'relative': gap / size if size else None,
            'max_abs': max(float((a[k].double().cpu() - b[k].double().cpu()).abs().max()) for k in a)}


def spread(values: list) -> dict:
    ordered = sorted(values)
    return {'median': ordered[len(ordered) // 2], 'min': ordered[0], 'max': ordered[-1], 'all': values}


def base(saved: Saved, args) -> dict:
    """``ready`` and ``optimize`` as they are, timed whole; each update's result against the captured one."""
    out = {'updates': []}
    for n in args.updates:
        for repeat in range(args.repeats):
            collector = saved.collector(n)
            ppo, network = saved.ppo(n)
            t0 = sync()
            collector.ready(network, torch.device('cuda'))
            t1 = sync()
            saved.seed(n)
            stats = ppo.optimize(network, collector.buffer)
            t2 = sync()
            after = saved.load(f'after{n}')
            out['updates'].append({
                'update': n, 'repeat': repeat, 'ready': t1 - t0, 'optimize': t2 - t1, 'load': os.getloadavg()[0],
                'minibatches': stats['losses/updates'], 'captured_minibatches': after['stats']['losses/updates'],
                'peak_gb': torch.cuda.max_memory_reserved() / 2 ** 30,
                'against_captured': difference(network.state_dict(), after['network'],
                                               saved.load(f'before{n}')['network']),
                'stats': {k: stats[k] for k in ('losses/approx_kl', 'losses/policy_loss', 'losses/value_loss',
                                                'losses/rehearse_kl', 'losses/aux_hit', 'losses/teacher_kl')}})
            print(json.dumps(out['updates'][-1]), flush=True)
    return out


class Marks:
    """Seconds between marks; ``wait``: the card is synchronised at every mark, so each part holds its own work."""

    def __init__(self, wait: bool):
        self.wait, self.seconds, self.counts = wait, defaultdict(float), defaultdict(int)
        self.last = sync()

    def __call__(self, name: str):
        now = sync() if self.wait else time.perf_counter()
        self.seconds[name] += now - self.last
        self.counts[name] += 1
        self.last = now


def loop(ppo, network, buffer, mark, minibatches=None) -> tuple[dict, int]:
    """``PPO.optimize``'s path for a lab PPO arm, with ``mark`` between its parts (the same calls in the same order)."""
    cfg, optimizer = ppo.config, ppo.optimizer
    network.train()
    batch = buffer.flatten(ppo.device)
    mark('flatten: batch to the card')
    rows = batch['actions'].shape[0]
    size = rows // cfg.minibatches
    held = held_out(ppo.aux_losses, network, batch)
    mark('held_out: hit head read on the batch (metric)')
    kept = {k: v.detach().clone() for k, v in network.state_dict().items()}
    kept_optimizer = copy.deepcopy(optimizer.state_dict())
    mark('snapshot of weights and Adam')
    clipfracs, updates, exceeded = [], 0, False
    for _ in range(cfg.num_epochs):
        if exceeded:
            break
        order = torch.randperm(rows, device=ppo.device)
        for part in torch.tensor_split(order, cfg.minibatches):
            mb = (part[:, None] * 1 + torch.arange(1, device=ppo.device)).reshape(-1)
            obs = {k: v[mb] for k, v in batch['obs'].items()}
            mark('gather the minibatch')
            out, joint_of = minibatch_forward(network, obs, batch['masks'][mb], batch['actions'][mb])
            mark('forward: own rows')
            logratio = out.log_prob - batch['logprobs'][mb]
            ratio = logratio.exp()
            with torch.no_grad():
                (-logratio).mean()
                approx_kl = ((ratio - 1) - logratio).mean()
                clipfracs.append(((ratio - 1.0).abs() > cfg.clip_coeff).float().mean().item())
            adv = batch['advantages'][mb]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg_loss = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1 - cfg.clip_coeff,
                                                                 1 + cfg.clip_coeff)).mean()
            v_loss = 0.5 * (out.value.view(-1) - batch['returns'][mb]).pow(2).mean()
            loss = pg_loss - ppo.ent_coeff * out.entropy.mean() + cfg.vf_coeff * v_loss
            mark('PPO loss (one .item())')
            teacher_kl = joint_kl(batch['teacher_joint'][mb], joint_of(), batch['teacher_weight'][mb])
            loss = loss + ppo.teacher_coeff * teacher_kl
            mark('teacher term')
            r_obs, r_masks, r_joint, _ = ppo.rehearsal.sample(size, ppo.device)
            mark('rehearsal draw and copy')
            rehearse_kl = joint_kl(r_joint, network.joint_log_probs(r_obs, r_masks))
            loss = loss + ppo.rehearsal_coeff * rehearse_kl
            mark('forward: rehearsal rows')
            term, _ = aux_loss(ppo.aux_losses, out.aux, batch, mb)
            loss = loss + term
            mark('hit loss')
            optimizer.zero_grad()
            loss.backward()
            mark('backward')
            nn.utils.clip_grad_norm_(network.parameters(), cfg.max_grad_norm)
            mark('clip the gradient')
            optimizer.step()
            mark('Adam')
            updates += 1
            stop = bool(approx_kl > cfg.target_kl)
            mark('KL check (sync)')
            if stop or (minibatches and updates >= minibatches):
                exceeded = True
                break
    network.eval()
    with torch.no_grad():
        network.head_entropies(batch['obs'], batch['masks'], batch['actions'])
    network.train()
    mark('head entropies on the batch (metric)')
    stats = {'approx_kl': approx_kl.item(), 'pg': pg_loss.item(), 'v': v_loss.item(),
             'rehearse': rehearse_kl.item(), 'teacher': teacher_kl.item()}
    float(torch.var(batch['returns'] - batch['values']))
    mark('final statistics')
    del kept, kept_optimizer, held
    return stats, updates


def parts(saved: Saved, args) -> dict:
    """The update's parts: with the card synchronised at every mark (each part's own time), and without (where the
    learner's thread is while the card works behind it)."""
    out: dict = {'rows': []}
    for n in args.updates:
        for repeat in range(args.repeats):
            for wait in (True, False):
                collector = saved.collector(n)
                ppo, network = saved.ppo(n)
                collector.ready(network, torch.device('cuda'))
                saved.seed(n)
                began = sync()
                mark = Marks(wait)
                stats, updates = loop(ppo, network, collector.buffer, mark)
                total = sync() - began
                out['rows'].append({'update': n, 'repeat': repeat, 'synchronised': wait, 'total': total,
                                    'minibatches': updates, 'load': os.getloadavg()[0], 'stats': stats,
                                    'parts': dict(mark.seconds), 'counts': dict(mark.counts),
                                    'against_captured': difference(network.state_dict(),
                                                                   saved.load(f'after{n}')['network'],
                                                                   saved.load(f'before{n}')['network'])})
                print(json.dumps(out['rows'][-1]), flush=True)
    return out


def ready(saved: Saved, args) -> dict:
    """``MultiCollector.ready``'s parts."""
    out: dict = {'rows': []}
    for n in args.updates:
        for _ in range(args.repeats):
            collector = saved.collector(n)
            _, network = saved.ppo(n)
            began, mark = sync(), Marks(True)
            for c in collector.collectors:
                buffer = c.buffer
                last = buffer.recompute(network, torch.device('cuda'))
                mark('recompute log-probs and values')
                buffer.add_bootstrap()
                buffer.compute_returns(last)
                mark('returns (GAE on the CPU)')
                metrics = RolloutMetrics()
                metrics.add_steps(buffer.actions.reshape(-1, 3).numpy(), buffer.frames.reshape(-1).numpy(),
                                  buffer.interrupts.reshape(-1).numpy())
                for event in c.episodes:
                    metrics.add_episode(event['info'])
                c.tracker.update(buffer.jobs.numpy(), buffer.steps.numpy(), buffer.dones[:, -1].numpy() > 0,
                                 c.episodes)
                mark('metrics')
            labels = []
            for key, c in zip(collector.keys, collector.collectors):
                obs, masks = BufferSet.rows(c.buffer)
                mark('teacher labels: flatten the rows')
                labels.append(collector.teachers.label(key, obs, masks))
                mark('teacher labels: copy, forward, copy back')
            out['rows'].append({'update': n, 'total': sync() - began, 'load': os.getloadavg()[0],
                                'parts': dict(mark.seconds)})
            print(json.dumps(out['rows'][-1]), flush=True)
    return out


def terms(saved: Saved, args) -> dict:
    """Each loss term's own backward on one minibatch (``autograd.grad`` over the kept graph), and what each term's
    gradient amounts to."""
    n = args.updates[0]
    collector = saved.collector(n)
    ppo, network = saved.ppo(n)
    collector.ready(network, torch.device('cuda'))
    batch = collector.buffer.flatten('cuda')
    network.train()
    cfg, size = ppo.config, batch['actions'].shape[0] // ppo.config.minibatches
    params = list(network.parameters())
    seconds = defaultdict(list)
    norms = {}
    for i in range(args.repeats * 5 + 3):
        mb = torch.randperm(batch['actions'].shape[0], device='cuda')[:size]
        obs = {k: v[mb] for k, v in batch['obs'].items()}
        r_obs, r_masks, r_joint, _ = ppo.rehearsal.sample(size, 'cuda')
        t = sync()
        out, joint_of = network.evaluate_and_joint(obs, batch['masks'][mb], batch['actions'][mb])
        t, seconds['forward own rows'] = sync(), seconds['forward own rows'] + [sync() - t]
        joint = joint_of()
        t, seconds['joint log-probs own rows'] = sync(), seconds['joint log-probs own rows'] + [sync() - t]
        r_joint_now = network.joint_log_probs(r_obs, r_masks)
        t, seconds['forward rehearsal rows'] = sync(), seconds['forward rehearsal rows'] + [sync() - t]
        ratio = (out.log_prob - batch['logprobs'][mb]).exp()
        adv = batch['advantages'][mb]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        losses = {
            'policy, entropy': torch.max(-adv * ratio, -adv * ratio.clamp(1 - cfg.clip_coeff, 1 + cfg.clip_coeff)
                                         ).mean() - ppo.ent_coeff * out.entropy.mean(),
            'value': cfg.vf_coeff * 0.5 * (out.value - batch['returns'][mb]).pow(2).mean(),
            'teacher (weight 0)': joint_kl(batch['teacher_joint'][mb], joint, batch['teacher_weight'][mb]),
            'hit': aux_loss(ppo.aux_losses, out.aux, batch, mb)[0],
            'rehearsal': ppo.rehearsal_coeff * joint_kl(r_joint, r_joint_now)}
        for name, loss in losses.items():
            t = sync()
            grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            seconds[f'backward {name}'].append(sync() - t)
            norms[name] = float(torch.sqrt(sum((g.double() ** 2).sum() for g in grads if g is not None)))
        t = sync()
        torch.autograd.grad(sum(losses.values()), params)
        seconds['backward all in one'].append(sync() - t)
        if i < 3:
            seconds.clear()
    return {'seconds': {k: spread(v) for k, v in seconds.items()}, 'gradient_norms': norms, 'rows': size,
            'load': os.getloadavg()[0]}


def trace(saved: Saved, args) -> dict:
    """A torch-profiled whole update (operators and kernels), its trace kept."""
    from torch.profiler import ProfilerActivity, profile  # pylint: disable=import-outside-toplevel
    n = args.updates[0]
    for _ in range(2):          # the first: allocations, cuBLAS handles
        collector = saved.collector(n)
        ppo, network = saved.ppo(n)
        collector.ready(network, torch.device('cuda'))
        saved.seed(n)
        ppo.optimize(network, collector.buffer)
    collector = saved.collector(n)
    ppo, network = saved.ppo(n)
    path = args.out / f'update{n}.trace.json.gz'
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with torch.profiler.record_function('## ready'):
            collector.ready(network, torch.device('cuda'))
            torch.cuda.synchronize()
        saved.seed(n)
        with torch.profiler.record_function('## optimize'):
            stats = ppo.optimize(network, collector.buffer)
            torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    averages = prof.key_averages()
    (args.out / f'update{n}.tables.txt').write_text(
        averages.table(sort_by='self_cuda_time_total', row_limit=60, max_name_column_width=70) + '\n\n'
        + averages.table(sort_by='self_cpu_time_total', row_limit=60, max_name_column_width=70), encoding='utf-8')
    return {'trace': str(path), 'minibatches': stats['losses/updates'], 'load': os.getloadavg()[0],
            **read_trace(path)}


def read_trace(path: Path) -> dict:
    """What a trace says of its ``## optimize`` (or, without one, all of it): the share of its time the card ran
    something, kernels and copies by kind and size, and the largest kernels."""
    events = json.loads(gzip.open(path, 'rt').read())['traceEvents']
    window = [(e['ts'], e['ts'] + e['dur']) for e in events if e.get('name') == '## optimize'
              and e.get('cat') == 'user_annotation']
    gpu = [e for e in events if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
    begin, end = window[0] if window else (min(e['ts'] for e in gpu), max(e['ts'] + e['dur'] for e in gpu))
    gpu = sorted((e for e in gpu if begin <= e['ts'] <= end), key=lambda e: e['ts'])
    busy, at = 0.0, begin
    gaps = []
    for e in gpu:
        start, stop = max(at, e['ts']), e['ts'] + e['dur']
        if e['ts'] > at:
            gaps.append(e['ts'] - at)
        busy += max(0.0, stop - start)
        at = max(at, stop)
    kinds: dict = defaultdict(lambda: [0, 0.0, 0])
    for e in gpu:
        kind = e['name'] if e['cat'] != 'kernel' else 'kernel'
        kinds[kind][0] += 1
        kinds[kind][1] += e['dur'] / 1e6
        kinds[kind][2] += int(e.get('args', {}).get('bytes', 0) or 0)
    kernels: dict = defaultdict(lambda: [0, 0.0])
    for e in gpu:
        if e['cat'] == 'kernel':
            kernels[e['name'][:120]][0] += 1
            kernels[e['name'][:120]][1] += e['dur'] / 1e6
    runtime: dict = defaultdict(lambda: [0, 0.0])
    for e in events:
        if e.get('cat') == 'cuda_runtime' and begin <= e['ts'] <= end:
            runtime[e['name']][0] += 1
            runtime[e['name']][1] += e['dur'] / 1e6
    return {'seconds': (end - begin) / 1e6, 'gpu_busy_seconds': busy / 1e6, 'gpu_busy_share': busy / (end - begin),
            'gap_seconds': sum(gaps) / 1e6, 'gaps_over_1ms': sum(g for g in gaps if g > 1000) / 1e6,
            'kinds': dict(kinds), 'runtime': dict(sorted(runtime.items(), key=lambda kv: -kv[1][1])[:15]),
            'kernels': dict(sorted(kernels.items(), key=lambda kv: -kv[1][1])[:40])}


def modules(saved: Saved, args) -> dict:
    """The card's time by the part of the network (and of the losses) that launched it, forward and backward: a traced
    update with a named range around every part; a backward kernel belongs to the part whose forward operator made its
    graph node (torch's sequence numbers)."""
    from torch.profiler import ProfilerActivity, profile, record_function  # pylint: disable=import-outside-toplevel
    from triforce import ppo as ppo_module  # pylint: disable=import-outside-toplevel
    from triforce.nets import base as nets_base  # pylint: disable=import-outside-toplevel
    n = args.updates[0]
    collector = saved.collector(n)
    ppo, network = saved.ppo(n)
    collector.ready(network, torch.device('cuda'))
    saved.seed(n)
    open_ranges: list = []

    def enter(name):
        def hook(*_):
            scope = record_function('@' + name)
            scope.__enter__()
            open_ranges.append(scope)
        return hook

    def leave(*_):
        open_ranges.pop().__exit__(None, None, None)
    for name, module in network.named_modules():
        if name and (name.count('.') == 0 or name.startswith(('grid_encoder.body.', 'transformer.layers.'))):
            module.register_forward_pre_hook(enter(name))
            module.register_forward_hook(leave)

    def ranged(owner, name):
        inner = getattr(owner, name)

        def call(*a, **k):
            with record_function('@' + name):
                return inner(*a, **k)
        setattr(owner, name, call)
        return owner, name, inner
    patched = [ranged(nets_base, 'factored_evaluate'), ranged(nets_base, 'factored_joint'),
               ranged(ppo_module, 'joint_kl'), ranged(ppo_module, 'aux_loss'), ranged(ppo_module, 'held_out'),
               ranged(ppo.rehearsal, 'sample'), ranged(collector.buffer, 'flatten'),
               ranged(network, 'head_entropies'), ranged(ppo.optimizer, 'step'),
               ranged(ppo_module.nn.utils, 'clip_grad_norm_')]
    path = args.out / f'modules{n}.trace.json.gz'
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        stats = ppo.optimize(network, collector.buffer)
        torch.cuda.synchronize()
    for owner, name, inner in patched:
        setattr(owner, name, inner)
    prof.export_chrome_trace(str(path))
    events = json.loads(gzip.open(path, 'rt').read())['traceEvents']
    ranges = defaultdict(list)
    ops: dict = {}
    made: dict = {}
    for e in events:
        if e.get('cat') == 'user_annotation' and e['name'].startswith('@'):
            ranges[e['tid']].append((e['ts'], e['ts'] + e['dur'], e['name'][1:]))
        elif e.get('cat') == 'cpu_op':
            ops.setdefault(e['args'].get('External id'), e)
    WHOLE = ('held_out', 'head_entropies', 'flatten')

    def part_of(e) -> str:
        inside = [r for r in ranges.get(e['tid'], ()) if r[0] <= e['ts'] <= r[1]]
        for r in inside:
            if r[2] in WHOLE:
                return r[2]
        return min(inside, key=lambda r: r[1] - r[0])[2] if inside else 'other'
    for e in ops.values():
        sequence, back = e['args'].get('Sequence number', -1), e['args'].get('Fwd thread id', 0)
        if sequence is not None and sequence >= 0 and not back:
            made[sequence] = part_of(e)         # the last operator with the number made the node
    backward = sorted(((e['ts'], e['ts'] + e['dur'], e['tid'], e['args']['Sequence number']) for e in ops.values()
                       if e['args'].get('Fwd thread id', 0) and e['args'].get('Sequence number', -1) >= 0))
    out: dict = defaultdict(lambda: [0.0, 0, 0.0, 0])
    for e in events:
        if e.get('cat') not in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            continue
        op = ops.get(e['args'].get('External id'))
        name, at = 'other', 0
        if op is not None:
            name = part_of(op)
            if name == 'other':
                around = [b for b in backward if b[2] == op['tid'] and b[0] <= op['ts'] <= b[1]]
                if around:
                    name, at = made.get(around[0][3], 'other'), 2
        out[name][at] += e['dur'] / 1e3
        out[name][at + 1] += 1
    return {'minibatches': stats['losses/updates'],
            'parts_ms_forward_backward': dict(sorted(out.items(), key=lambda kv: -(kv[1][0] + kv[1][2])))}


def repeat(saved: Saved, args) -> dict:
    """Is today's update deterministic? The same saved update run again and again: the first minibatch's gradient and
    the whole update's weights, bit for bit, and the size of the gap against the update."""
    n = args.updates[0]
    out: dict = {'updates': [], 'first_gradient': []}
    first = None
    for i in range(args.repeats + 1):
        collector = saved.collector(n)
        ppo, network = saved.ppo(n)
        collector.ready(network, torch.device('cuda'))
        saved.seed(n)
        advantages = torch.cat([c.buffer.advantages.reshape(-1) for c in collector.collectors])
        grads = {}

        def keep(optimizer, *_, grads=grads, network=network):
            if not grads:
                grads.update({k: p.grad.detach().clone() for k, p in network.named_parameters()})
        handle = ppo.optimizer.register_step_pre_hook(keep)
        stats = ppo.optimize(network, collector.buffer)
        handle.remove()
        now = {'grads': grads, 'weights': {k: v.clone() for k, v in network.state_dict().items()},
               'advantages': advantages, 'minibatches': stats['losses/updates']}
        if first is None:
            first = now
            continue
        zero = {k: torch.zeros_like(v) for k, v in grads.items()}
        out['first_gradient'].append({**difference(first['grads'], grads, zero), 'parameters_that_differ': [
            k for k in grads if not torch.equal(grads[k], first['grads'][k])]})
        out['updates'].append({'inputs_equal': torch.equal(advantages, first['advantages']),
                               'minibatches': [first['minibatches'], now['minibatches']],
                               **difference(first['weights'], now['weights'], saved.load(f'before{n}')['network'])})
        print(i, json.dumps(out['updates'][-1]), flush=True)
    return out


def exact(saved: Saved, args) -> dict:
    """The lean update's level 1 against the update as it was, under torch's deterministic kernels: equal bits in the
    returns, the weights, Adam's state and every statistic; the first run of level 1 draws its rehearsal rows from host
    memory, the later ones from the card. Level 0 again shows the ruler itself."""
    lean.use_deterministic_kernels()
    old, new = Saved(saved.folder), Saved(saved.folder, 1)
    out: dict = {'rows': []}
    for n in args.updates:
        first = old.run(n)
        for name, other in (('0 again', old), ('1', new), ('1 again', new)):
            on_card = new.rehearsal is not None and bool((new.rehearsal.placed or {}).get('card'))
            got = other.run(n)
            moved = sorted(k for k in first['stats'] if got['stats'].get(k) != first['stats'][k])
            row = {'update': n, 'level': name, 'rehearsal_was_on_card': on_card,
                   'minibatches': got['stats']['losses/updates'],
                   'returns': torch.equal(first['returns'], got['returns']),
                   'weights': all(torch.equal(v, got['weights'][k]) for k, v in first['weights'].items()),
                   'adam': all(torch.equal(v, got['adam'][k]) for k, v in first['adam'].items()),
                   'statistics_that_differ': moved, 'statistics': len(first['stats']),
                   'seconds': [first['ready'] + first['optimize'], got['ready'] + got['optimize']]}
            out['rows'].append(row)
            print(json.dumps(row), flush=True)
    out['equal'] = all(r['returns'] and r['weights'] and r['adam'] and not r['statistics_that_differ']
                       for r in out['rows'])
    return out


def rounding(saved: Saved, args) -> dict:
    """Level 2 against level 0. The recompute's log-probs and values, and the first minibatch's gradient from one set of
    them, by both in 64-bit floats (the same mathematics agrees to about 1e-15) and in 32, with the convolutions in the
    card's TF32 (torch's default) and without. Then whole updates each way: the weights' gap in the update's own size
    from level 0's and from level 0's without TF32 (the nearest to the mathematics that an update can be run in), and
    the seconds. Last the actions that change under one shared draw."""
    levels = {0: Saved(saved.folder), 2: Saved(saved.folder, 2)}
    grads: dict = {}
    read: dict = {}
    targets: dict = {}
    single = torch.Tensor.float
    n = args.updates[0]
    for name, bits, level, tf32 in (('0', 32, 0, True), ('0 without TF32', 32, 0, False), ('2', 32, 2, True),
                                    ('2 without TF32', 32, 2, False), ('0 in 64 bits', 64, 0, True),
                                    ('2 in 64 bits', 64, 2, True)):
        with full_convolutions(not tf32):
            own = levels[level]
            collector = own.collector(n)
            ppo, network = own.ppo(n)
            collector.ready(network, torch.device('cuda'))
            batch = collector.buffer.flatten('cuda')
            batch.pop('held_aux', None)
            targets = targets or {k: v for k, v in batch.items() if k != 'obs'}
            batch.update(targets)
            if bits == 64:
                torch.Tensor.float = torch.Tensor.double
                network.double()
                batch = {k: v.double() if k != 'obs' and v.is_floating_point() else v for k, v in batch.items()}
                batch['obs'] = {k: v.double() if v.is_floating_point() else v for k, v in batch['obs'].items()}
                ppo.optimizer = torch.optim.Adam(network.parameters())
            ppo.config.num_epochs, ppo.config.minibatches, ppo.aux_losses = 1, 1, []
            kept: dict = {}
            ppo.optimizer.register_step_pre_hook(lambda *_, kept=kept, network=network: kept.update(
                {k: p.grad.detach().double().clone() for k, p in network.named_parameters() if p.grad is not None}))
            try:
                read[name] = recomputed(network, batch)
                part = {k: v if k == 'obs' else v[::8] for k, v in batch.items()}
                part['obs'] = {k: v if k == lean.GRID_TABLE else v[::8] for k, v in batch['obs'].items()}
                own.seed(n)
                ppo.optimize(network, SimpleNamespace(flatten=lambda _, part=part: part))
            finally:
                torch.Tensor.float = single
            grads[name] = kept
            del ppo, network, batch, part
            torch.cuda.empty_cache()
    exact_grad, exact_read = grads['0 in 64 bits'], read['0 in 64 bits']
    zero = {k: torch.zeros_like(v) for k, v in exact_grad.items()}
    out: dict = {'gradient_against_level_0_in_64_bits': {
        name: difference(exact_grad, g, zero)['relative'] for name, g in grads.items()}}
    out['recompute_against_level_0_in_64_bits'] = {
        name: {k: {'rms': float((v - exact_read[k]).pow(2).mean().sqrt()), 'max': float((v - exact_read[k]).abs().max())}
               for k, v in values.items()} for name, values in read.items()}
    print(json.dumps(out), flush=True)
    out['updates'] = []
    for n in args.updates:
        start = saved.load(f'before{n}')['network']
        runs = {}
        for name, level, tf32 in (('0', 0, True), ('0 again', 0, True), ('0 without TF32', 0, False), ('2', 2, True),
                                  ('2 again', 2, True), ('2 without TF32', 2, False)):
            with full_convolutions(not tf32):
                runs[name] = levels[level].run(n)
        row = {'update': n, 'minibatches': {k: v['stats']['losses/updates'] for k, v in runs.items()},
               'seconds': {k: round(v['ready'] + v['optimize'], 2) for k, v in runs.items()},
               **{f'weights_gap_from_{other}': {k: difference(runs[other]['weights'], v['weights'], start)['relative']
                                                for k, v in runs.items() if k != other}
                  for other in ('0', '0 without TF32')},
               'statistics': {k: [run['stats'][k] for run in runs.values()] for k in runs['0']['stats']}}
        out['updates'].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'statistics'}), flush=True)
    out['picks'] = picks(levels, args.updates)
    print(json.dumps(out['picks']), flush=True)
    return out


@contextmanager
def full_convolutions(on: bool):
    """``on``: convolutions in 32-bit floats, not in TF32."""
    before = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = not on
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = before


@torch.no_grad()
def recomputed(network, batch: dict) -> dict:
    """The rollout's log-probs and values as ``RolloutBuffer.recompute`` takes them (its chunks), as 64-bit floats."""
    network.eval()
    parts = []
    for rows in torch.arange(len(batch['masks']), device='cuda').split(4096):
        out = network.evaluate(lean.take_rows(batch['obs'], rows), batch['masks'][rows], batch['actions'][rows])
        parts.append((out.log_prob.double(), out.value.double()))
    return {name: torch.cat(column) for name, column in zip(('log_prob', 'value'), zip(*parts))}


@torch.no_grad()
def picks(levels: dict, updates: list) -> dict:
    """The network's action on every row of the rollouts at level 0 and at level 2, under one shared Gumbel draw."""
    changed, rows, widest = 0, 0, 0.0
    for n in updates:
        for family in levels[0].load(f'rollout{n}'):
            obs = {k: v[:, :-1].reshape(-1, *v.shape[2:]).cuda() for k, v in family['tensors']['observation'].items()}
            masks = family['tensors']['masks'][:, :-1].reshape(-1, 143).cuda()
            noise = -torch.log(-torch.log(torch.rand(len(masks), NOISE_SIZE, device='cuda').clamp(1e-9, 1 - 1e-9)))
            heads = [own.network(n).eval()._heads(obs) for own in levels.values()]
            taken = [factored_evaluate(h, masks, noise=noise).actions for h in heads]
            changed += int((taken[0] != taken[1]).any(-1).sum())
            rows += len(masks)
            widest = max(widest, *(float((getattr(heads[0], k) - getattr(heads[1], k)).abs().max())
                                   for k in ('kind', 'direction', 'duration', 'value')))
    return {'rows': rows, 'actions_that_change': changed, 'widest_logit_or_value_gap': widest}


def speed(saved: Saved, args) -> dict:
    """The seconds of the saved updates at every level, the levels in turn (alone: nothing of ours beside them)."""
    levels = {level: Saved(saved.folder, level) for level in (0, 1, 2)}
    out: dict = {'rows': []}
    for repeat_ in range(args.repeats + 1):
        for n in args.updates:
            for level in ((0, 1, 2) if repeat_ % 2 else (2, 1, 0)):
                torch.cuda.reset_peak_memory_stats()
                got = levels[level].run(n)
                if repeat_:         # the first round: allocations, the rehearsal's rows placed
                    out['rows'].append({'update': n, 'level': level, 'ready': got['ready'], 'optimize': got['optimize'],
                                        'minibatches': got['stats']['losses/updates'], 'load': os.getloadavg()[0],
                                        'peak_allocated_gb': torch.cuda.max_memory_allocated() / 2 ** 30})
                    print(json.dumps(out['rows'][-1]), flush=True)
    return out


def ceiling(saved: Saved, args) -> dict:
    """The arithmetic of a minibatch (torch's FLOP counter) and what the card does at the network's own shapes."""
    from torch.utils.flop_counter import FlopCounterMode  # pylint: disable=import-outside-toplevel
    n = args.updates[0]
    collector = saved.collector(n)
    ppo, network = saved.ppo(n)
    collector.ready(network, torch.device('cuda'))
    batch = collector.buffer.flatten('cuda')
    network.train()
    size = batch['actions'].shape[0] // ppo.config.minibatches
    mb = torch.arange(size, device='cuda')
    obs = {k: v[mb] for k, v in batch['obs'].items()}
    from torch.nn.attention import SDPBackend, sdpa_kernel  # pylint: disable=import-outside-toplevel
    with FlopCounterMode(display=False) as forward, sdpa_kernel(SDPBackend.MATH):
        out, joint_of = network.evaluate_and_joint(obs, batch['masks'][mb], batch['actions'][mb])
        loss = out.log_prob.mean() + out.value.mean() + out.entropy.mean() + out.aux['hit'].mean()
        joint = joint_of()
        loss = loss + torch.where(torch.isfinite(joint), joint, 0.0).mean()
    with FlopCounterMode(display=False) as backward, sdpa_kernel(SDPBackend.MATH):
        loss.backward()
    result = {'rows': size, 'forward_flops': forward.get_total_flops(), 'backward_flops': backward.get_total_flops(),
              'by_module': {m: sum(v.values()) for m, v in forward.get_flop_counts().items()},
              'by_op': {str(k): v for k, v in forward.get_flop_counts()['Global'].items()},
              'input_bytes_a_row': {k: v[0].numel() * v.element_size() for k, v in batch['obs'].items()},
              'batch_bytes': sum(v.numel() * v.element_size() for v in [*batch['obs'].values(),
                                 *(x for k, x in batch.items() if k != 'obs')]),
              'parameters': {k: p.numel() for k, p in network.named_parameters()}, 'matmul_tflops': {}}
    for dtype in (torch.float32, torch.bfloat16):
        for rows, width in ((size, 768), (2 * size, 768), (size * 11, 768), (16384, 4096)):
            a = torch.randn(rows, width, device='cuda', dtype=dtype)
            b = torch.randn(width, width, device='cuda', dtype=dtype)
            for _ in range(5):
                a @ b  # pylint: disable=pointless-statement
            t = sync()
            for _ in range(50):
                a @ b  # pylint: disable=pointless-statement
            result['matmul_tflops'][f'{dtype} {rows}x{width}'] = 50 * 2 * rows * width * width / (sync() - t) / 1e12
    x = torch.randn(256 * 2 ** 20, device='cuda')
    y = torch.empty_like(x)
    y.copy_(x)
    t = sync()
    for _ in range(50):
        y.copy_(x)
    result['memory_copy_gb_s'] = 50 * 2 * x.numel() * 4 / (sync() - t) / 1e9
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--saved', type=Path, default=ROOT / 'target/fu/r3c1')
    parser.add_argument('--level', type=int, default=0, help="the lean update's level (the measurements but exact, "
                        "rounding and speed, which compare them)")
    parser.add_argument('--what', default='base,ready,parts,terms,trace,repeat,ceiling')
    parser.add_argument('--updates', type=lambda t: [int(x) for x in t.split(',')], default=[2])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--out', type=Path, default=Path.home() / 'zelda/research/fast-update/raw')
    parser.add_argument('--deterministic', action='store_true', help="torch's deterministic kernels throughout")
    args = parser.parse_args()
    jobs.require_job()
    if args.deterministic:
        lean.use_deterministic_kernels()
    args.out.mkdir(parents=True, exist_ok=True)
    saved = Saved(args.saved, args.level)
    if args.what != 'exact':        # its kernels are chosen before anything runs
        saved.run(args.updates[0])  # one update first: allocations, cuBLAS handles
    for i, what in enumerate(args.what.split(',')):
        print(f'== {what}', flush=True)
        result = globals()[what](saved, args)
        (args.out / f'{what}.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
        jobs.progress(i + 1, len(args.what.split(',')), 'measurements')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

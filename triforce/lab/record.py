"""Teacher-labelled datasets for offline work (docs/lab.md "Datasets").

    python -m triforce.lab.record --families zol stalfos-keese-gel --actor teacher --rollouts 20 --out DIR

Plays rollouts like lab training (``collect.MultiCollector``: each family's pool, envs split by ``--parallel``) with
the teachers acting (``--actor teacher``) or a given student (``--actor student --student CKPT``), and writes one
``DIR/shard-<n>.npz`` per rollout: every observation key, ``action_mask``, ``action`` (the one taken),
``teacher_joint`` (the family teacher's joint log-probs, ``[n, 352]``, ``-inf`` illegal), ``teacher_value``,
``family`` (index into ``families`` in ``DIR/dataset.json``), ``health_lost``, ``hits`` and ``blocked`` (the action
taken's) and ``beam_lined`` (the directions a sword shot fired from the decision's state would meet a monster out of
melee range, ``Direction`` bits: round 39's beam labels, from ``zelda::beams``' projection).
With ``--try-others K:P`` (as lab training's: the look-ahead tries K other candidates on a share P of the decisions,
the play unchanged) also ``tried_actions`` ``[n, K, 3]`` and ``tried_lost`` ``[n, K]`` (1 lost health, 0 not, -1
untried): hit labels on the actor's own states, recorded with no update. ``--state-route ROUTE`` keeps every family
to that route's states (as lab training's); ``--teacher KEY=CKPT`` has another network play a family's rooms (with
``--actor teacher``: one actor a family, e.g. each family's own combination).  A teacher whose checkpoint its health
check flags (``lab.health``: taken after a collapse) is refused unless ``--allow-unhealthy-teacher KEY`` names it;
``dataset.json`` records every teacher's health (``teacher_health``). ``--spoil-aid`` (the spoil aid, a teacher aid
and never the full model's: ``docs/spoil-aid.md``): with a live weapon bomb the swings that would spoil it get
probability 0 in ``teacher_joint`` (the rest renormalised) and, the teacher acting, are not drawn; every shard has
``spoil_vetoed`` (int32 bits over ``_native.SPOIL_AID_JOINTS``, 0: the row untouched), ``spoil_mass`` (float16, the
teacher's probability taken out), ``spoil_left`` (float16, its probability on swings left unjudged: they are judged
likeliest first until under 0.02) and ``spoil_replaced`` (bool, the actor's draw was swapped); ``dataset.json`` says
``spoil_aid`` ('act' or 'label'). ``--hit-aid`` (the hit aid, another teacher aid: docs/rust-actor.md "The hit aid",
"In a recording"): the actions that cost a hit get probability 0 in ``teacher_joint`` where the visit ended well
(``hit_label``) and, the teacher acting, are not drawn; every shard has ``hit_judged``, ``hit_refused`` and ``hit_wrong``
(uint8 ``[n, 44]``: the 352 joint actions' bits, ``np.packbits``: judged; refused; out of the room by a wrong way), ``hit_mass``
(float16, the teacher's probability taken out, 0: the row untouched), ``hit_kept`` (float32, its probability on what
the label holds), ``hit_left`` (float16, its probability on actions
not judged), ``hit_sure`` (bool: edited, and 2% or less of the teacher was left, so the label is its clean actions
alone), ``hit_replaced`` (bool, the actor's draw was swapped), ``visit`` (int64, the visit's key) and ``visit_won``
(bool); ``dataset.json`` says ``hit_aid``."""

import argparse
import json
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .. import _native, gpu, registry, store
from ..events import progress_job
from ..jobs import announce, work
from ..nets.serve import flag
from .collect import MultiCollector, Teachers, data_options, parse_families, teacher_paths
from .health import Unhealthy, check_allowed, check_teachers

HIT_AID = 'hits:16:4:0.25:8:16'      # the sweep's pick, T1's setting (Dec 26)
HIT_PLAIN = ('7x0d', '7x2a')         # T1: hardly fewer touches (Wallmaster), 15% and 8% slower
OVERLAP_ENV = 'TRIFORCE_RECORD_OVERLAP'     # '0': each shard labelled and written before the next rollout starts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog='python -m triforce.lab.record', description=__doc__.split('\n\n')[0])
    parser.add_argument('--families', nargs='+', required=True, metavar='KEY[=YAML]')
    parser.add_argument('--actor', default='teacher', choices=['teacher', 'student'])
    parser.add_argument('--student', default=None, help="checkpoint acting with --actor student")
    parser.add_argument('--rollouts', type=int, default=10)
    parser.add_argument('--steps-per-env', type=int, default=512)
    parser.add_argument('--parallel', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--models-dir', default=None)
    parser.add_argument('--states-dir', default=None)
    parser.add_argument('--data', action='append', default=[], metavar='KIND=NAME',
                        help="read this store snapshot of a data kind (harvested, trajectories) for every task, as "
                             "lab.train --data (lab.collect.with_data)")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--state-route', default=None, metavar='ROUTE',
                        help="every family on this route's states alone (lab.collect.route_only), as lab training's")
    parser.add_argument('--teacher', nargs='*', default=[], metavar='KEY=CKPT',
                        help="a family's teacher (the actor with --actor teacher) other than the one playing it today")
    parser.add_argument('--allow-unhealthy-teacher', nargs='*', default=[], metavar='KEY',
                        help="record with these keys' teachers although their checkpoint's health check flags it "
                             "(triforce.lab.health); recorded in dataset.json")
    parser.add_argument('--out', required=True)
    parser.add_argument('--logs-dir', default=None, help="the log folder's root (default logs/, $TRIFORCE_LOGS_DIR)")
    parser.add_argument('--try-others', default=None, metavar='K:P',
                        help="the look-ahead's verdict on K other candidates on a share P of the decisions")
    parser.add_argument('--spoil-aid', action='store_true',
                        help="the spoil aid, a teacher aid (docs/spoil-aid.md): with a live weapon bomb the swings "
                             "that would spoil it are taken out of the teacher's labels (and, the teacher acting, out "
                             "of its draws); each shard marks the rows it edited")
    hit_aid_arguments(parser)
    return parser.parse_args(argv)


def hit_aid_arguments(parser):
    """``--hit-aid`` and ``--hit-aid-plain``, this recorder's and stage 2's."""
    parser.add_argument('--hit-aid', nargs='?', const=HIT_AID, default=None, metavar='hits:K:S:R:A:N',
                        help="the hit aid, a teacher aid (docs/rust-actor.md \"In a recording\"; bare: "
                             f"{HIT_AID}): the actions that cost a hit are taken out of the teacher's labels in visits "
                             "that end well and, the teacher acting, out of its draws")
    parser.add_argument('--hit-aid-plain', nargs='*', default=list(HIT_PLAIN), metavar='ROOM',
                        help=f"rooms the hit aid leaves alone (7x0d; a cellar 9x4fc; default {' '.join(HIT_PLAIN)})")
    parser.add_argument('--hit-aid-sure-plain', nargs='*', default=[], metavar='ROOM',
                        help="rooms where the label of a teacher sure of a refused action (2%% or less left) stays its own")


def hit_options(args) -> dict | None:
    """``MultiCollector``'s ``hit_aid`` of ``hit_aid_arguments``' options; None: off."""
    if args.hit_aid is None:
        return None
    if not args.hit_aid.startswith('hits:'):
        raise SystemExit(f"--hit-aid {args.hit_aid}: hits:K:S:R:A:N")
    try:
        registry.parse_act(f'sample+{args.hit_aid}')
    except ValueError as error:
        raise SystemExit(f"--hit-aid: {error}") from None

    def rooms(names):
        caves = [len(name) == 5 and name.endswith('c') for name in names]
        tags = [store.parse_room(name[:4] if cave else name).split('x') for name, cave in zip(names, caves)]
        return [(int(level), int(room, 16), cave) for (level, room), cave in zip(tags, caves)]
    return {'aid': args.hit_aid, 'plain': rooms(args.hit_aid_plain), 'sure_plain': rooms(args.hit_aid_sure_plain)}


def shard_arrays(batch: dict) -> dict:
    """A flattened rollout (``BufferSet.flatten('cpu')``) as one shard's arrays (the module docstring): every
    observation key, the mask, the action taken, the teacher's labels, the family index, the taken action's outcome
    (``health_lost``, ``hits``, ``blocked``, ``beam_lined``) and, with ``--try-others``, the look-ahead's verdicts.
    ``scripts/experiments/r36_merge_record.py`` writes its shards with it too (stage 2: one recording carries the
    teachers' labels and the hit labels). With the spoil aid (a teacher aid: ``spoil_label``) the teacher's labels
    are the aided ones, and ``spoil_vetoed``, ``spoil_mass``, ``spoil_left`` and ``spoil_replaced`` say which rows
    were edited and how much of the swings' probability was left unjudged. With the hit aid (``hit_label``, after it)
    the batch is one of ``settled``'s."""
    arrays = {f'obs/{k}': v.numpy() for k, v in batch['obs'].items()}
    joint = batch['teacher_joint']
    if 'spoil_vetoed' in batch:
        joint, mass = spoil_label(joint, batch['spoil_vetoed'])
        arrays.update(spoil_vetoed=batch['spoil_vetoed'].numpy().astype(np.int32),
                      spoil_mass=mass.numpy().astype(np.float16), spoil_replaced=batch['spoil_replaced'].numpy(),
                      spoil_left=batch['spoil_left'].numpy().astype(np.float16))
    if 'hit_refused' in batch:
        judged = batch['hit_judged']
        left = torch.where(judged, 0.0, joint.float().exp()).sum(dim=1)
        joint, mass = hit_label(joint, batch)
        kept = torch.where(torch.isfinite(joint), batch['teacher_joint'].float().exp(), torch.zeros(())).sum(dim=1)
        arrays.update(hit_mass=mass.numpy().astype(np.float16), hit_kept=kept.numpy(), hit_left=left.numpy().astype(np.float16),
                      hit_sure=(mass > 0).numpy() & batch['hit_sure'].numpy(),
                      hit_replaced=batch['hit_replaced'].numpy(), visit_won=batch['visit_won'].numpy(),
                      visit=batch['job'].numpy(),
                      hit_judged=np.packbits(judged.numpy(), axis=1),
                      hit_refused=np.packbits(batch['hit_refused'].numpy(), axis=1),
                      hit_wrong=np.packbits(batch['hit_wrong'].numpy(), axis=1))
    arrays.update(action_mask=batch['masks'].numpy(), action=batch['actions'].numpy(),
                  teacher_joint=joint.numpy(), teacher_value=batch['teacher_value'].numpy(),
                  family=batch['family'].numpy(), health_lost=batch['health_lost'].numpy(),
                  hits=batch['hits'].numpy(), blocked=batch['blocked'].numpy(),
                  beam_lined=batch['beam_lined'].numpy())
    if 'tried_lost' in batch:
        arrays.update(tried_actions=batch['tried_actions'].numpy(), tried_lost=batch['tried_lost'].numpy(),
                      tried_blocked=batch['tried_blocked'].numpy())
    return arrays


def refuse_label(joint: torch.Tensor, refused: torch.Tensor, least: float = 0.02) -> tuple[torch.Tensor, torch.Tensor]:
    """A teacher aid's edit of its labels, the only one: ``joint`` ``[n, 352]`` log-probs (-inf where illegal),
    ``refused`` ``[n, 352]`` bool. A row with a refused legal action gets it at -inf and the rest renormalised; a row
    whose other actions hold ``least`` of the probability or less stays as it was (scaled up they would be noise), and
    so does a row that refuses nothing, bit for bit. Returns (the labels, the probability taken out per row ``[n]``
    float32: above 0 exactly where the row was edited)."""
    out = refused & torch.isfinite(joint)
    kept = torch.where(out, torch.full((), float('-inf')), joint.float())
    left = torch.logsumexp(kept, dim=1, keepdim=True)
    edit = out.any(dim=1) & (left.squeeze(1).exp() > least)
    labels = torch.where(edit.unsqueeze(1), kept - left, joint.float()).to(joint.dtype)
    mass = torch.where(out, joint.float().exp(), torch.zeros(())).sum(dim=1)
    return labels, torch.where(edit, mass, torch.zeros(()))


def spoil_label(joint: torch.Tensor, vetoed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The spoil aid's edit of a teacher's labels (a teacher aid, never the full model's: ``docs/spoil-aid.md``),
    ``refuse_label`` of ``vetoed`` ``[n]``: bits over ``_native.SPOIL_AID_JOINTS`` (the swings that would spoil a live
    weapon bomb). A row with no other legal action (never seen: MOVE and WAIT are never vetoed) is left as it was."""
    joints = torch.as_tensor(_native.SPOIL_AID_JOINTS, dtype=torch.int64)
    bits = (vetoed.to(torch.int64).unsqueeze(1) >> torch.arange(len(joints))) & 1
    out = torch.zeros(joint.shape, dtype=torch.bool)
    rows, cols = torch.nonzero(bits, as_tuple=True)
    out[rows, joints[cols]] = True
    return refuse_label(joint, out, least=0.0)


def hit_label(joint: torch.Tensor, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The hit aid's edit of a teacher's labels (``refuse_label``) by ``batch``'s verdicts (``settled``'s): in a visit that
    ended well, a row to edit (``hit_edits``: something was refused) loses what was refused and every way out of the room
    but the objective's; scaling up what is left must not feed a wrong door (T1: the aid's lost runs were wrong exits
    after a run of refusals beside one). A teacher sure of the refused action (``hit_sure``: 2% or less is left) keeps
    ``hit_clean`` alone, the ones the aid followed in every future at no cost: what it would do there under the aid (T1:
    half of the aid's replacements were that unlikely)."""
    out = batch['hit_refused'] | batch['hit_wrong'] | (batch['hit_sure'].unsqueeze(1) & ~batch['hit_clean'])
    return refuse_label(joint, out & (batch['visit_won'] & batch['hit_edits']).unsqueeze(1), least=0.0)


def start_name(info: dict) -> str:
    """The start an episode's terminal ``info`` names: its state's name, or its track's where it began on one (a track's
    states are files ``NNNN.state``)."""
    return str((info.get('curriculum') or {}).get('track') or info.get('start_state', '?'))


def settled(shards):
    """``rollout_shards``' pairs under the hit aid, each held back until every visit in it has ended, with
    ``visit_won`` ``[n]`` (the visit ended in success) and ``visit_start`` (a list: its start state) in the batch. A
    visit still open when the recording ends hasn't ended well, and its start is None."""
    waiting, ended = deque(), {}

    def done(batch, episodes):
        ends = [ended.get(job, (None, False)) for job in batch['job'].tolist()]
        batch['visit_start'] = [start for start, _ in ends]
        batch['visit_won'] = torch.tensor([won for _, won in ends], dtype=torch.bool)
        return batch, episodes

    for batch, episodes in shards:
        ended.update({e['job']: (start_name(e['info']), e['info']['outcome'] == 'success') for e in episodes})
        waiting.append((batch, episodes))
        while waiting and all(job in ended for job in waiting[0][0]['job'].unique().tolist()):
            yield done(*waiting.popleft())
    while waiting:
        yield done(*waiting.popleft())


def main(argv=None) -> Path:
    args = parse_args(argv)
    hit_aid = hit_options(args)
    from ..nets.serve import learner_process  # pylint: disable=import-outside-toplevel
    # Its labelling uses the GPU beside the actors' server: graphs captured at a network's first batch, while nothing
    # else uses the GPU, replayed from then on (as the lab trainer; Perf56). ``TRIFORCE_SERVE_GRAPHS=0``: eager.
    learner_process(graphs=True)
    if args.actor == 'student' and not args.student:
        raise SystemExit("--actor student needs --student CKPT")
    out = Path(args.out)
    families = parse_families(args.families, args.parallel, state_route=args.state_route, curriculum=False,
                              states_dir=args.states_dir, data=data_options(args.data))
    keys = [f.key for f in families]
    root = registry.models_root(args.models_dir)
    overrides = dict(t.split('=', 1) for t in args.teacher)
    try:
        check_allowed(args.allow_unhealthy_teacher, keys)
        health = check_teachers({k: str(p) for k, p in teacher_paths(keys, root, overrides, args.state_route).items()},
                                args.allow_unhealthy_teacher, 'lab.record')
    except Unhealthy as error:
        raise SystemExit(str(error)) from None
    total = args.rollouts * args.steps_per_env * args.parallel
    announce('record', work(train_steps=total), 'lab-record',
             gpu.serving('lab recording', games=args.parallel, steps=args.steps_per_env, families=sorted(args.families),
                         teachers=sorted(args.teacher), student=args.student))
    with progress_job('lab-record', 'eval', total, unit='decisions', root=args.logs_dir,
                      work=work(train_steps=total)) as progress:
        out.mkdir(parents=True, exist_ok=True)
        configs = {f.key: f.config for f in families}
        teachers = Teachers(keys, args.device, root, checkpoints=overrides, route=args.state_route, configs=configs)
        if args.student:
            student, saved = registry.load_model(args.student)
            registry.check_forms(saved, args.student, list(configs.values()))
        else:
            student = teachers.networks[keys[0]]
        from .train import parse_try_others  # pylint: disable=import-outside-toplevel
        collector = MultiCollector(families, out / 'run', args.steps_per_env, 0.99, 0.95, seed=args.seed,
                                   states_dir=args.states_dir, teachers=teachers, actor=args.actor,
                                   tried=parse_try_others(args.try_others), spoil_aid=args.spoil_aid,
                                   hit_aid=hit_aid)
        (out / 'dataset.json').write_text(json.dumps({
            'families': keys, 'actor': args.actor, 'student': args.student, 'teachers': teachers.paths,
            'teacher_health': health, 'try_others': args.try_others, 'state_route': args.state_route,
            'spoil_aid': collector.spoil_aid, 'hit_aid': collector.hit_aid,
            'envs': collector.shares, 'steps_per_env': args.steps_per_env, 'seed': args.seed}, indent=2),
            encoding='utf-8')
        try:
            shards = rollout_shards(collector, student, args.device, args.rollouts)
            for shard, (batch, _) in enumerate(settled(shards) if hit_aid else shards):
                np.savez_compressed(out / f'shard-{shard:04d}.npz', **shard_arrays(batch))
                print(f"[record] shard {shard}: {batch['masks'].shape[0]} rows", flush=True)
                progress.update(progress.done + batch['masks'].shape[0])
        finally:
            collector.close()
    return out


def rollout_shards(collector: MultiCollector, network, device, rollouts: int):
    """Each of ``rollouts`` rollouts of ``collector`` played by ``network``, readied and flattened on the CPU
    (``BufferSet.flatten``), with its episode events: ``(batch, episodes)`` in order. The next rollout plays while
    the caller writes this one (Perf56: the collector's two buffers, as a training's rollout runs during its update;
    the rollout after it, which reuses this buffer, starts only once the caller asks for the next shard). The same
    rollouts, played by the same weights; ``TRIFORCE_RECORD_OVERLAP=0`` waits for each shard as before."""
    if rollouts <= 0:
        return
    overlap = flag(OVERLAP_ENV, True)
    collector.start(network)
    for shard in range(rollouts):
        collector.take()
        episodes = list(collector.episodes)
        more = shard + 1 < rollouts
        if overlap and more:
            collector.start(network)
        collector.ready(network, device)
        yield collector.buffer.flatten('cpu'), episodes
        if not overlap and more:
            collector.start(network)


def load(directory) -> tuple[dict, dict]:
    """(dataset.json, every shard's arrays concatenated) of a recorded dataset."""
    directory = Path(directory)
    meta = json.loads((directory / 'dataset.json').read_text(encoding='utf-8'))
    shards = [np.load(path) for path in sorted(directory.glob('shard-*.npz'))]
    return meta, {key: np.concatenate([s[key] for s in shards]) for key in shards[0].files}


if __name__ == '__main__':
    os.environ.setdefault('PYTHONUNBUFFERED', '1')
    sys.exit(0 if main() else 1)

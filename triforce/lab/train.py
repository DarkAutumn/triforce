"""Lab training: one network over several families at once, with today's networks as teachers (docs/lab.md).

    python -m triforce.lab.train --name zol-skg --families zol@d3first stalfos-keese-gel@d3first \\
        --state-route d3first --parallel 8 --iterations 80 --teacher-coeff 1.0 --teacher-hold 20 --teacher-fade 60

Each ``--families`` item is a policy key, optionally with its task yaml (``zol@d3first=path/zol.yaml``); a key's
own yaml stays its task definition.  The run lives in ``<models>/<name>/<run-id>`` and every member family gets a
link ``<models>/<family>/<run-id>`` to it, so ``promote``, ``evaluate``, ``eval-chain``, ``select-checkpoint`` and
``triforce list`` treat it as each family's run (``runner.Policies`` loads it once).

Modes: ``ppo`` (default; the teacher term KL(teacher ‖ student) beside PPO with ``--teacher-coeff``, held
``--teacher-hold`` iterations, then fading linearly over ``--teacher-fade`` to ``--teacher-floor``, 0 by default)
and ``imitate`` (no PPO: the student minimises the KL alone; ``--actor student`` collects on the student's own
states, DAgger-style, the distribution it will play; ``--actor teacher`` on the teachers', a fixed distribution for
capacity tests).
Metrics are logged per family (``family/<key>/...``) beside the merged ones.  The job's log folder (``--logs-dir``)
holds a plan of kind ``lab-train`` and a stream a family (``RunLog``), so the training GUI draws the run: one group,
a row a family.

Also (docs/lab.md): auxiliary targets (``--aux OUTPUT=TARGET:COEFF``) and look-ahead labels for candidates not taken
(``--try-others K:P``, training only); a recurrent network (``LabNet.initial_state``) trains on sequences of
``--bptt`` decisions from stored states; ``--sampling need`` shares the rows by each family's need (``--need-target-for``
a family's own target); ``--teacher-weight`` scales or removes a family's teacher term; ``--rehearse`` keeps tasks
outside the rollout in the loss by their stored teacher rows; demonstrations (``--demos``, and each family task's own
``demos:`` unless ``--no-task-demos``: one pool of rows, one weight), the early stop (``--stop-success``) and numbered
checkpoints (``--checkpoint-every``) as in ``triforce train``.

The generation's teachers (docs/lab.md "Groups of families", "The recipe on record", "Refusals", "Resume"):
``--group NAME`` trains a teacher of ``triforce/groups.yaml`` (its members, its route's states); ``run.json`` holds the
run's manifest (``lab.recipe.build``: ``triforce manifest diff`` reads it) and ``--same-recipe-as RUN --except KEY,...``
refuses a run that differs from RUN in more; the run refuses tasks that disagree on the observation, a network that
reads a block its tasks leave at zero (or does not read one they fill), a task drawing two routes' states, a task's
``warm_start``, and demonstrations recorded without a key the network reads (``lab.recipe``); an interrupted run
(SIGTERM, the queue's stop, a crash) is continued with ``--resume NAME/RUN`` and the same command line.

A teacher's health (docs/lab.md "A teacher's health", ``lab.health``): when a run ends (its checkpoint saved, the run
not interrupted) its numbered checkpoints and its final one are judged by its ``metrics.jsonl`` and the verdict
written into the run (``health.json``, before a store run is sealed; a failure there is printed and the run sealed
anyway); a run that uses teachers (the teacher term, a key of weight 0 aside; ``--rehearse``'s recorded labels)
prints a line a teacher and refuses one whose checkpoint is flagged, or has no training metrics to judge, unless
``--allow-unhealthy-teacher KEY`` names it, and records every teacher's health in ``run.json`` beside its manifest
(``teacher_health``, and each resume's entry: the gate runs again).

A run frozen on the KL rollback (``lab.health``'s FROZEN: ``health.ROLLBACK_STREAK`` updates in a row rolled back) is
stopped the iteration it gets there, instead of rolling back the rest of its iterations: its ``HEALTH:`` line and the
job's health say so, its checkpoint is saved, it ends with status ``frozen`` (judged and sealed as an ended run) and
the command exits ``EXIT_FROZEN``.  ``--no-frozen-stop`` trains on, as every run did before Dec 22.
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from .. import gpu, lean, lineage, manifest, nets, paths, registry, repair, store
from ..best_of_n import success_by_state
from ..demos import load_demos, recipe as demo_recipe, row_weights
from ..inputs import MissingInput, check_arrival_table, check_unfitted_hearts, task_demos
from ..events import EventLog, logged_job, write_json_atomic
from ..jobs import Speed, announce, report_health, work
from ..jobspeed import lookahead_text, network_name
from ..jobs import progress as job_progress
from ..nets.base import LabNet
from ..nets.hitnet import sampled_share
from ..nets.serve import flag, learner_process, serve_mode
from ..metrics import MetricsLogger, format_summary
from ..ppo import PPO, IterationResult, PPOConfig, joint_kl, minibatch_forward, shared_heads, sync_rollouts
from ..train import (CONFIRM_EPISODES, EXIT_INTERRUPTED, EarlyStop, curriculum_spec, interrupt_on_sigterm,
                     interrupts_held, resolve_warm_start, run_status)
from . import groups, health, watch
from .auxiliary import JUDGED, AuxLoss, aux_loss, held_out
from .collect import (MultiCollector, NeedSampler, Teachers, data_options, demos_folder, parse_families,
                      teacher_paths)
from .recipe import (Refused, build as build_recipe, check_clips_off, check_demos, check_network_reads,
                     check_obs_agree, check_rehearsal, check_routes, check_same, check_warm_start, create_network,
                     network_reads, read_reference, when_set, widen_loaded)
from .rehearse import CARD_ENV, STAGED_ENV, Rehearsal

REFERENCE = Path(__file__).with_name('reference.json')
KIND = 'lab-train'          # the plan kind of a lab run's log folder
EXIT_FROZEN = 4             # the run stopped FROZEN (lab.health): its updates kept rolling back
# The run's numbers (besides the family's own) every family's progress event carries: the teacher term and the
# auxiliary losses are the one network's.
SHARED_METRICS = ('losses/teacher_kl', 'charts/teacher_agreement', 'losses/approx_kl', 'losses/policy_loss',
                  'losses/value_loss', 'losses/entropy')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog='python -m triforce.lab.train', description=__doc__.split('\n\n')[0])
    parser.add_argument('--name', required=True, help="the run's set name: <models>/<name>/<run-id>")
    parser.add_argument('--families', nargs='+', default=None, metavar='KEY[=YAML]',
                        help="the run's tasks (or --group)")
    parser.add_argument('--group', default=None, metavar='NAME',
                        help="a teacher of triforce/groups.yaml: its members are --families, its route --state-route")
    parser.add_argument('--task', nargs='*', default=[], metavar='KEY=YAML',
                        help="with --group: a member's task file instead of its own (an experiment arm extending it)")
    parser.add_argument('--all-routes', action='store_true',
                        help="let a task without state_routes draw d2first's states beside d3first's (refused otherwise "
                             "without --state-route)")
    parser.add_argument('--allow-warm-start', action='store_true',
                        help="train although a task names a warm_start (the lab never loads it)")
    parser.add_argument('--allow-clips-off', action='store_true',
                        help="train although a task plays some episodes with CLIP masked (clips.off_share above 0; "
                             "the owner's decision before a retrain, clips on by default)")
    parser.add_argument('--resume', default=None, metavar='NAME/RUN',
                        help="continue an interrupted run (the same command line): weights, optimizer, counters, "
                             "each task's curriculum progress and the need sampler restored, to the same total")
    parser.add_argument('--same-recipe-as', default=None, metavar='RUN',
                        help="refuse to start unless this run's manifest (triforce.manifest) is RUN's (a run dir or "
                             "a store run NAME/RUN) but for the run's identity and seeds and --except's keys")
    parser.add_argument('--except', dest='except_', type=lambda text: [k for k in text.split(',') if k],
                        default=[], metavar='KEY,...',
                        help="with --same-recipe-as or --resume: the keys this run changes (a key names every "
                             "manifest path whose dotted parts it matches)")
    parser.add_argument('--shares', nargs='*', default=[], metavar='KEY=W', help="env shares (default equal)")
    parser.add_argument('--arch', default=None, choices=nets.names(),
                        help=f"the network's class (default: the group file's with --group, else {nets.ZELDA})")
    parser.add_argument('--arch-config', default=None,
                        help="JSON settings of the architecture (with --group: over the group file's, by key)")
    parser.add_argument('--load', default=None,
                        help="checkpoint or run dir to start from (its arch; a hitnet the run's tokens give more "
                             "groups is widened, their inputs zero: docs/lab.md \"Continuing with a new input\")")
    parser.add_argument('--repair-untrained', action='store_true',
                        help="--load: neutralise what the loaded network was never trained on (docs/lab.md \"What the "
                             "parent never saw\"); a run whose tasks offer the magic wand always does")
    parser.add_argument('--accept-unjudged', action='store_true',
                        help="with that: start though the network's history can't say whether something these tasks show "
                             "was ever trained (it is left as it is)")
    parser.add_argument('--mode', default='ppo', choices=['ppo', 'imitate'])
    parser.add_argument('--actor', default='student', choices=['student', 'teacher'],
                        help="who acts in the rollouts (imitate only; ppo always the student)")
    parser.add_argument('--teacher-coeff', type=float, default=0.0, help="KL(teacher || student) weight (0: off)")
    parser.add_argument('--teacher-value-coeff', type=float, default=0.0, help="½(V - V_teacher)² weight")
    parser.add_argument('--teacher-hold', type=int, default=0, help="iterations at the full weight")
    parser.add_argument('--teacher-fade', type=int, default=0,
                        help="iterations over which the weight then falls to --teacher-floor (0: stays)")
    parser.add_argument('--teacher-floor', type=float, default=0.0,
                        help="the weight the fade stops at and keeps (Stage52: a teacher faded to 0 let the student "
                             "drift off the teachers' play; 0: faded out)")
    parser.add_argument('--teacher', nargs='*', default=[], metavar='KEY=CKPT', help="teacher overrides")
    parser.add_argument('--allow-unhealthy-teacher', nargs='*', default=[], metavar='KEY',
                        help="use these keys' teachers (the teacher term's, or the rehearsed cache's recorded ones) "
                             "although their checkpoint's health check flags it (triforce.lab.health); recorded in "
                             "the manifest")
    parser.add_argument('--parallel', type=int, default=8)
    parser.add_argument('--iterations', type=int, default=100)
    parser.add_argument('--steps-per-update', type=int, default=PPOConfig.target_steps)
    parser.add_argument('--learning-rate', type=float, default=PPOConfig.learning_rate)
    parser.add_argument('--ent-coeff', type=float, default=PPOConfig.ent_coeff)
    parser.add_argument('--epochs', type=int, default=PPOConfig.num_epochs)
    parser.add_argument('--vf-coeff', type=float, default=PPOConfig.vf_coeff,
                        help="the critic's ½(V - R)² weight in PPO's loss (Ppo53: its gradient reaches the policy "
                             "through the shared trunk)")
    parser.add_argument('--rollback-lr-factor', type=float, default=PPOConfig.rollback_lr_factor,
                        help="multiply the learning rate by this after every update PPO's KL guard rolls back (0.5 "
                             "halves it, again after each further rollback; default 1: the same step size is tried "
                             "again, where a run can freeze)")
    parser.add_argument('--rollback-lr-clean', type=int, default=PPOConfig.rollback_lr_clean,
                        help="with --rollback-lr-factor: the full learning rate returns after this many updates in a "
                             "row that were not rolled back (default 0: it stays lowered for the rest of the run)")
    parser.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    parser.add_argument('--run-id', default=None)
    parser.add_argument('--models-dir', default=None)
    parser.add_argument('--team', default=None,
                        help="the store's team teachers and --load names resolve in (NAME, current, "
                             "NAME+SLOT=RUN...); the run is allocated in the store and sealed at the end")
    parser.add_argument('--states-dir', default=None)
    parser.add_argument('--data', action='append', default=[], metavar='KIND=NAME',
                        help="read this store snapshot of a data kind (harvested, trajectories, demos) for every task, "
                             "as `triforce train --data` (lab.collect.with_data: the task's harvested_snapshot, its "
                             "curriculum's <snapshot>/<family>; the task's demos files from the demos snapshot); "
                             "default: this checkout's own folder while it has one, else the kind's current snapshot")
    parser.add_argument('--save-every', type=int, default=10)
    parser.add_argument('--checkpoint-every', type=int, default=0,
                        help="also keep a numbered checkpoint every N iterations (select-checkpoint reads them)")
    parser.add_argument('--checkpoint-keep', type=int, default=0, help="numbered checkpoints kept (0: all)")
    parser.add_argument('--no-curriculum', action='store_true')
    parser.add_argument('--state-route', default=None, metavar='ROUTE',
                        help="every family on this route's states alone (lab.collect.route_only: state_routes, the "
                             "start-state globs the route has, the curriculum tracks explored from its states)")
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--aux', nargs='*', default=None, metavar='OUTPUT=TARGET:COEFF',
                        help="a loss on the network's auxiliary output OUTPUT against TARGET (hit, hit_or_blocked, "
                             "damaged, hearts_lost, frames; lab/auxiliary.py) weighted COEFF")
    parser.add_argument('--try-others', default=None, metavar='K:P',
                        help="on a share P of the decisions, try the policy's next K candidates in the env and keep "
                             "whether each lost health and whether a Bubble touched Link (training only; the 'hit' "
                             "and 'hit_or_blocked' targets' extra labels)")
    parser.add_argument('--bptt', type=int, default=16,
                        help="a recurrent network's sequence length (truncated back-propagation through time)")
    parser.add_argument('--sampling', default='fixed', choices=['fixed', 'need'],
                        help="rows per family: fixed (equal decisions an env) or by need (NeedSampler)")
    parser.add_argument('--need-target', default='teacher',
                        help="the success a family needs: 'teacher' (its key's success in lab/reference.json) or a "
                             "number for every family")
    parser.add_argument('--need-floor', type=float, default=0.05, help="a family's weight beside its need")
    parser.add_argument('--need-window', type=int, default=100, help="recent episodes a family's success reads")
    parser.add_argument('--need-target-for', nargs='*', default=[], metavar='KEY=X',
                        help="a family's own need target (overrides --need-target for it)")
    parser.add_argument('--teacher-weight', nargs='*', default=[], metavar='KEY=W',
                        help="weight of a family's rows in the teacher term (default 1; 0: no teacher for it)")
    parser.add_argument('--rehearse', default=None, metavar='CACHE',
                        help="a distillation cache (r36_merge_distill.py cache): KL to its teacher rows of the keys "
                             "not rolled out, every minibatch (lab.rehearse)")
    parser.add_argument('--rehearse-keys', nargs='*', default=None,
                        help="the keys rehearsed (default: every key of the cache not in --families)")
    parser.add_argument('--rehearse-rows', type=int, default=300_000, help="rows held, equal a key")
    parser.add_argument('--rehearse-coeff', type=float, default=1.0)
    parser.add_argument('--rehearse-value-coeff', type=float, default=0.0,
                        help="weight of ½(V − V_teacher)² on the rehearsed rows, so the rooms not rolled out keep their "
                             "teachers' values (0: off, they drift)")
    parser.add_argument('--demos', nargs='+', default=None, metavar='FILE',
                        help="demonstration files (triforce.demos) behavior-cloned during PPO (--demo-coeff), with the "
                             "families' task demos")
    parser.add_argument('--demo-coeff', type=float, default=None,
                        help="the cloning weight (default: the tasks' demos: coeff, else 0.2)")
    parser.add_argument('--no-task-demos', action='store_true',
                        help="leave out the demonstration files the families' tasks declare (demos:)")
    parser.add_argument('--stop-success', type=float, default=None,
                        help="stop once every family's start-state-balanced training success >= this for "
                             "--stop-patience iterations and an evaluation of each confirms it")
    parser.add_argument('--stop-patience', type=int, default=5)
    parser.add_argument('--no-frozen-stop', action='store_true',
                        help="train on although the run is FROZEN (lab.health: ROLLBACK_STREAK updates in a row "
                             "rolled back by PPO's KL guard); without it the run stops there with status 'frozen'")
    parser.add_argument('--logs-dir', default=None,
                        help="the root of the run's log folder (default logs/, $TRIFORCE_LOGS_DIR)")
    args = parser.parse_args(argv)
    if args.mode == 'imitate':
        # ``imitate`` minimises KL(teacher ‖ student) at weight 1 (+ --teacher-value-coeff, the aux losses) alone: the
        # PPO terms, the schedule, the per-family weights and rehearsal are not in its loss, so a flag for them would
        # be recorded in the manifest as applied while doing nothing.
        ignored = [flag for flag, value, default in (
            ('--teacher-coeff', args.teacher_coeff, (0.0, 1.0)), ('--teacher-hold', args.teacher_hold, (0,)),
            ('--teacher-fade', args.teacher_fade, (0,)), ('--teacher-floor', args.teacher_floor, (0.0,)),
            ('--teacher-weight', args.teacher_weight, ([],)), ('--rehearse', args.rehearse, (None,)),
            ('--vf-coeff', args.vf_coeff, (PPOConfig.vf_coeff,)),
            ('--rollback-lr-factor', args.rollback_lr_factor, (PPOConfig.rollback_lr_factor,)),
            ('--rollback-lr-clean', args.rollback_lr_clean, (PPOConfig.rollback_lr_clean,))) if value not in default]
        if ignored:
            parser.error(f"{', '.join(ignored)}: --mode imitate does not use them (its loss is the teachers' KL at "
                         f"weight 1, --teacher-value-coeff and --aux)")
        args.teacher_coeff = 1.0
    elif args.actor == 'teacher':
        parser.error("--actor teacher is for --mode imitate (PPO trains on the student's own samples)")
    if not 0.0 <= args.teacher_floor <= max(args.teacher_coeff, 0.0):
        parser.error(f"--teacher-floor {args.teacher_floor}: the weight the fade stops at lies in [0, --teacher-coeff "
                     f"{args.teacher_coeff}]")
    if args.teacher_floor > 0 and args.teacher_fade <= 0:
        parser.error(f"--teacher-floor {args.teacher_floor} without --teacher-fade: the weight never fades, so it "
                     f"never reaches a floor (it stays --teacher-coeff {args.teacher_coeff})")
    if args.rehearse_value_coeff < 0 or (args.rehearse_value_coeff and not (args.rehearse and args.rehearse_coeff > 0)):
        parser.error(f"--rehearse-value-coeff {args.rehearse_value_coeff}: 0 or more, and only beside --rehearse with "
                     f"--rehearse-coeff above 0 (the same rows)")
    if args.vf_coeff < 0:
        parser.error(f"--vf-coeff {args.vf_coeff}: the critic's weight is 0 or more")
    if not 0.0 < args.rollback_lr_factor <= 1.0:
        parser.error(f"--rollback-lr-factor {args.rollback_lr_factor}: a factor in (0, 1] (0.5 halves the learning "
                     f"rate after a rolled-back update; 1 leaves it)")
    if args.rollback_lr_clean < 0 or (args.rollback_lr_clean and args.rollback_lr_factor == 1.0):
        parser.error(f"--rollback-lr-clean {args.rollback_lr_clean}: 0 or more updates, and only with "
                     f"--rollback-lr-factor below 1 (nothing is lowered without it)")
    for flag, value in (('--name', args.name), ('--run-id', args.run_id)):
        if value and '+' in value:
            parser.error(f"{flag}: '+' separates the slots of a team spec, so no --team could name this run; use '-' "
                         f"or '_'")
    return args


def teacher_coeff(args, iteration: int) -> float:
    """The teacher term's weight at (1-based) ``iteration``: held, then fading linearly to ``--teacher-floor`` (0: off)
    and staying there."""
    if args.teacher_fade <= 0 or iteration <= args.teacher_hold:
        return args.teacher_coeff
    faded = args.teacher_coeff * max(0.0, 1.0 - (iteration - args.teacher_hold) / args.teacher_fade)
    return max(args.teacher_floor, faded)


def initial_network(args, models, families):
    """(network, source, parent, repair): ``parent`` the loaded checkpoint's identity (``lineage.identity``), None from
    scratch.  ``--load`` resolves as ``triforce train``'s (``train.resolve_warm_start``: a path, a store run
    ``FAMILY/RUN``, a team slot ``family@route``, a family); refused when one of ``families`` has the split swing on
    and it never learned it (``registry.check_split``). A loaded ``hitnet`` the run's ``--arch-config`` (or group
    file) gives more token groups is widened to them (``recipe.widen_loaded``: the new inputs start at zero).  What the
    loaded network was never trained on (``triforce.repair``) is neutralised for a run whose tasks offer the magic wand
    or with ``--repair-untrained``; any other run starts from the loaded weights bit for bit, and only says what it
    found.  ``repair``: the report, for ``run.json``."""
    if args.load:
        try:
            path = resolve_warm_start(args.load, models)
        except MissingInput as error:
            raise SystemExit(f"--load: {error}") from None
        network, checkpoint = registry.load_model(path)
        registry.check_split(checkpoint, path, [f.config for f in families])
        # Before the network gets anything new: what is added starts at 0 and needs no repair.
        configs = [f.config for f in families]
        try:
            network, report = repair.warm_start(path, network, configs, args.states_dir,
                                                apply=repair.applies(configs, args.repair_untrained),
                                                accept=args.accept_unjudged)
        except repair.RepairError as error:
            raise SystemExit(f"--load {args.load}: {error}") from None
        print(f"[lab] --load {args.load}: {repair.describe(report)}", flush=True)
        network, added = widen_loaded(network, args.arch, json.loads(args.arch_config))
        if added:
            print(f"[lab] --load {args.load}: widened with the token group(s) {', '.join(added)} (their input "
                  "columns zero: it acts exactly as loaded"
                  + (f", but for the wand's forms where they are legal: {network.config['wand_share']:.0%} of the swings "
                     f"it plays, {sampled_share(network.config['wand_share']):.0%} of those it samples in training)"
                     if 'wand' in added else ")"), flush=True)
        return network, str(path), lineage.identity(checkpoint, path), report
    return create_network(args.arch, json.loads(args.arch_config)), None, None, None


def link_families(root: Path, name: str, run_id: str, keys: list[str]):
    """``<models>/<family>/<run-id>`` -> ``../<name>/<run-id>`` for every member family."""
    for family in sorted({registry.split_policy(k)[0] for k in keys}):
        link = registry.run_dir(family, run_id, root)
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists() and not link.is_symlink():
            link.symlink_to(Path('..') / name / run_id)


def imitate(network, optimizer, batch: dict, cfg: PPOConfig, value_coeff: float, aux_losses=()) -> dict:
    """One pass of the imitation-only update over ``batch`` (``BufferSet.flatten``): KL(teacher ‖ student)
    (+ ``value_coeff`` · ½(V − V_teacher)², + the auxiliary losses) in ``cfg.minibatches`` minibatches,
    ``cfg.num_epochs`` epochs; a recurrent network's in whole sequences (``ppo.minibatch_forward``)."""
    # pylint: disable=too-many-locals
    rows = batch['masks'].shape[0]
    device = batch['masks'].device
    sequence = batch.get('chunk_states')
    length = rows // sequence.shape[0] if sequence is not None else 1
    units = rows // length

    def forward(part):
        mb = (part[:, None] * length + torch.arange(length, device=device)).reshape(-1)
        obs = {k: v[mb] for k, v in batch['obs'].items()}
        out, joint_of = minibatch_forward(network, obs, batch['masks'][mb], batch['actions'][mb],
                                          None if sequence is None else (batch['starts'][mb], sequence[part]))
        return mb, out, joint_of

    network.train()
    kl = torch.tensor(0.0)
    stats: dict = held_out(list(aux_losses), network, batch) if aux_losses and sequence is None else {}
    for _ in range(cfg.num_epochs):
        for part in torch.tensor_split(torch.randperm(units, device=device), cfg.minibatches):
            mb, out, joint_of = forward(part)
            kl = joint_kl(batch['teacher_joint'][mb], joint_of())
            loss = kl
            if value_coeff > 0:
                loss = loss + value_coeff * 0.5 * (out.value - batch['teacher_value'][mb]).pow(2).mean()
            if aux_losses:
                term, aux_stats = aux_loss(list(aux_losses), out.aux, batch, mb)
                stats.update(aux_stats)
                loss = loss + term
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), cfg.max_grad_norm)
            optimizer.step()
    network.eval()
    with torch.no_grad():
        agree = []
        for part in torch.split(torch.arange(units, device=device), max(1, 4096 // length)):
            mb, _, joint_of = forward(part)
            agree.append(joint_of().argmax(-1) == batch['teacher_joint'][mb].argmax(-1))
    return {**stats, 'losses/teacher_kl': float(kl.detach()),
            'charts/teacher_agreement': float(torch.cat(agree).float().mean())}


def parse_try_others(text: Optional[str]) -> Optional[dict]:
    """``K:P`` -> ``EnvPool.rollout``'s ``tried`` settings."""
    if text is None:
        return None
    k, _, share = text.partition(':')
    try:
        tried = {'candidates': int(k), 'share': float(share or 1.0)}
    except ValueError as err:
        raise SystemExit(f"--try-others {text!r}: K:P (candidates, share of decisions)") from err
    if tried['candidates'] < 1 or not 0 < tried['share'] <= 1:
        raise SystemExit(f"--try-others {text!r}: K >= 1 and P in (0, 1]")
    return tried


class RunLog:
    """The run's log folder (``logs/<yymmdd>_<NNN>_lab-<name>``, docs/lab.md "What a lab job writes"): the plan
    ``training.json`` (kind ``KIND``, one run entry a family) and one stream a family, ``<family>.jsonl``, in
    ``triforce train``'s events (``start``, a ``progress`` an iteration, ``train_end``, ``end``): the iteration
    of N for every family alike, and in ``metrics`` the family's own numbers (``family/<key>/...`` without the
    prefix: success, balanced success, hearts, ``rows_share``, ``hits_taken_per_episode``, need) with the run's
    teacher coefficient (``teacher_coeff``) and losses (``SHARED_METRICS``, ``losses/aux_*``).  The training GUI
    draws the run as one group with a row a family."""

    def __init__(self, plan, keys: list[str], run_id: str, shape: tuple = (None, None, None)):
        self.plan = plan
        self.keys = keys
        self.streams = [EventLog(plan.directory / f'{key}.jsonl', specialist=key, run_id=run_id) for key in keys]
        self.began = time.time()
        self.start_steps = 0
        self.shape = shape          # (network, games, look-ahead): ``jobs.Speed``'s
        self.speed: Optional[Speed] = None

    @staticmethod
    def runs(keys: list[str], run_id: str, out_dir: Path, total: int, iterations: int) -> list[dict]:
        """The plan's run entries."""
        return [{'specialist': key, 'run_id': run_id, 'run_dir': str(out_dir), 'events': f'{key}.jsonl',
                 'target_steps': total, 'target_iterations': iterations} for key in keys]

    def start(self, **fields):
        """Every family's ``start`` (``start_steps``: where a resumed run continues; its rate counts from there)."""
        self.began = time.time()
        self.start_steps = int(fields.get('start_steps') or 0)
        total = fields.get('target_steps')
        self.speed = Speed(*self.shape, total=None if total is None else total - self.start_steps, began=self.began)
        for index, stream in enumerate(self.streams):
            stream.emit('start', **fields)
            self.plan.update_run(index, status='running')

    def progress(self, iteration: int, iterations: int, steps: int, target_steps: int, metrics: dict,
                 teacher: float):
        elapsed = time.time() - self.began
        done = steps - self.start_steps
        sps = done / elapsed if elapsed > 0 else 0.0
        eta = (target_steps - steps) / sps if sps else None
        shared = {key: value for key, value in metrics.items()
                  if key in SHARED_METRICS or key.startswith('losses/aux_')}
        job_progress(done, target_steps - self.start_steps, 'steps')
        if self.speed is not None:
            self.speed.update(done, metrics.get('charts/rollout_SPS'))
        for key, stream in zip(self.keys, self.streams):
            prefix = f'family/{key}/'
            own = {name[len(prefix):]: value for name, value in metrics.items() if name.startswith(prefix)}
            stream.emit('progress', iteration=iteration, iterations=iterations, steps=steps,
                        target_steps=target_steps, fraction=steps / target_steps if target_steps else None,
                        elapsed=round(elapsed, 1), sps=round(sps, 1), eta=None if eta is None else round(eta, 1),
                        metrics={**own, **shared, 'teacher_coeff': teacher})

    def end(self, status: str, **fields):
        """Every family's ``train_end`` and ``end`` (``status``: completed | early_stop | frozen | interrupted |
        error)."""
        for index, stream in enumerate(self.streams):
            if status != 'error':
                stream.emit('train_end', status=status, **fields)
            stream.emit('end', status=status, **fields)
            self.plan.update_run(index, status=status)


class FamilyStop:
    """``triforce train``'s early stop (``train.EarlyStop``) for a set of families: each family's own, fed with its
    cohorts; proposed once every family's holds (its balanced success >= the threshold for ``patience``
    iterations), confirmed by an evaluation of each family (``CONFIRM_EPISODES`` episodes a seed start state)
    whose success must reach the threshold too. Without the hearts and bombs plateau rules."""

    def __init__(self, args, collector: MultiCollector, steps_per_env: int):
        self.args = args
        self.collector = collector
        self.stops = {f.key: EarlyStop(args.stop_success, args.stop_patience,
                                       min_iterations=math.ceil(f.config.max_steps / steps_per_env)
                                       + args.stop_patience,
                                       seed_states=pool.start_states or None)
                      for f, pool in zip(collector.families, collector.pools)}

    def update(self, network, iteration: int, metrics: dict) -> bool:
        """One iteration; adds ``family/<key>/balanced_success_rate`` to ``metrics``; True: stop."""
        proposed = True
        for key, stop in self.stops.items():
            rollout = self.collector.by_family[key]
            proposed &= stop.update([counts for _, counts in rollout.cohorts], rollout.episodes,
                                    rollout.summary().get('in_flight/over_half_budget'))
            if stop.balanced is not None:
                metrics[f'family/{key}/balanced_success_rate'] = stop.balanced
        if not proposed:
            return False
        rates = {}
        # A copy of its own to serve (the review of Perf56): ``network.to_native()`` copies the weights into the
        # served copy the next rollout, running beside this check, is playing from (``Server.serve_copy``'s rule:
        # never while its rows are served); the copy dies with this check and its served index is freed.
        policy = copy.deepcopy(network).to_native()
        for family in self.collector.families:
            by_state = success_by_state(family.config, policy, CONFIRM_EPISODES,
                                        seed=(self.args.seed or 0) + iteration, parallel=self.args.parallel,
                                        states_dir=self.args.states_dir, act=registry.DEFAULT_ACT)
            episodes = sum(e for _, e in by_state.values())
            rates[family.key] = sum(s for s, _ in by_state.values()) / episodes if episodes else 0.0
        confirmed = all(rate >= self.args.stop_success for rate in rates.values())
        print(f"[lab] early stop check at iteration {iteration}: "
              + ' '.join(f'{k}={r:.3f}' for k, r in rates.items()) + (' -> stop' if confirmed else ' -> continue'),
              flush=True)
        if not confirmed:
            for stop in self.stops.values():
                stop.reset()
        return confirmed


# A resumed run's pools are seeded ``seed + RESUME_SEED_STRIDE × the iteration it resumes at``: fresh episodes, not the
# first iterations' again (a run that never stopped: ``seed``, as before).
RESUME_SEED_STRIDE = 1_000_003


def expand_group(args) -> Optional[groups.Group]:
    """``--group NAME``: its members become ``--families`` (a member's task the group file's ``tasks:`` names, else its
    own) and its route ``--state-route`` (refused beside ``--families`` or another ``--state-route``); ``--task
    KEY=YAML`` gives a member another task file (an experiment arm: a file that extends the member's own, GanonScout,
    Dec 8). A room member (``wallmaster@d3first[7x0d]``) trains as a room slot's key (``collect.room_task``: its room
    alone), and a family member whose room another teacher holds (``group.rooms_elsewhere``) without that room. Without
    it ``--families`` names the tasks."""
    if args.group is None:
        if not args.families:
            raise SystemExit("name the run's tasks: --families KEY[=YAML]... or --group NAME (triforce/groups.yaml)")
        if args.task:
            raise SystemExit("--task KEY=YAML is a group member's file: without --group name it in --families")
        return None
    if args.families:
        raise SystemExit(f"--group {args.group} and --families: one or the other (a group's members are its tasks)")
    group = groups.get(args.group)
    if args.state_route not in (None, group.route):
        raise SystemExit(f"--group {group.name} plays route {group.route}'s states, not --state-route "
                         f"{args.state_route}")
    members = list(group.members)
    tasks = dict(group.tasks)
    for item in args.task:
        key, _, path = item.partition('=')
        key = registry.canonical_policy(key)
        if key not in members or not path:
            raise SystemExit(f"--task {item}: KEY=YAML for a member of --group {group.name} ({', '.join(members)})")
        tasks[key] = path
    args.families = [f'{m}={tasks[m]}' if m in tasks else m for m in members]
    args.state_route = group.route
    return group


def apply_network(args, group: Optional[groups.Group]) -> Optional[dict]:
    """The run's ``--arch``, ``--arch-config``, ``--aux``, ``--try-others``: what the command line gives, else the
    group file's (``group.network``), else the lab's defaults.  A command-line ``--arch-config`` overrides the
    group's by key (all of it for another ``--arch``).  With a group: prints one line naming every key the command
    line changes from the file's, and returns each key's source (``group file``, ``command line``, ``default``) for the
    manifest; without one: None, and the arguments as given."""
    given = {'arch': args.arch, 'aux': args.aux, 'try_others': args.try_others,
             'arch_config': None if args.arch_config is None else json.loads(args.arch_config)}
    if group is None:
        args.arch = args.arch or nets.ZELDA
        args.arch_config = '{}' if args.arch_config is None else args.arch_config
        args.aux = [] if args.aux is None else args.aux
        return None
    pinned = group.network
    sources: dict = {}
    changed: list[str] = []

    def pick(key, default):
        if given[key] is None:
            sources[key] = 'group file' if key in pinned else 'default'
            return pinned.get(key, default)
        sources[key] = 'command line'
        if key in pinned and given[key] != pinned[key]:
            changed.append(f"{key} {json.dumps(pinned[key])} -> {json.dumps(given[key])}")
        return given[key]

    args.arch = pick('arch', nets.ZELDA)
    same_arch = pinned.get('arch', args.arch) == args.arch
    base = dict(pinned.get('arch_config') or {}) if same_arch else {}
    if given['arch_config'] is None:
        sources['arch_config'] = 'group file' if base else 'default'
        config = base
    else:
        sources['arch_config'] = 'command line'
        config = {**base, **given['arch_config']}
        changed += [f"arch_config.{key} {json.dumps(base[key]) if key in base else '(unset)'} -> "
                    f"{json.dumps(value)}" for key, value in given['arch_config'].items() if base.get(key) != value]
    if not same_arch and pinned.get('arch_config'):
        changed.append(f"arch_config: the file's is {pinned['arch']}'s, not used")
    args.arch_config = json.dumps(config, sort_keys=True)
    args.aux = list(pick('aux', []))
    args.try_others = pick('try_others', None)
    if changed:
        print(f"[lab] --group {group.name}: the command line overrides the group file's " + '; '.join(changed),
              flush=True)
    return sources


@dataclass
class Resume:
    """The run ``--resume`` continues: its folder, its store run (None in a models folder), its ``run.json`` and its
    checkpoint (None: interrupted before its first save; it starts over)."""
    out_dir: Path
    stored: Optional[store.Run]
    record: dict
    checkpoint: Optional[Path]


def find_resume(args, team, models) -> Resume:
    """``--resume NAME/RUN``: an open store run of this ``--name`` (a store team plays), else the models folder's
    ``<models>/<name>/<run>``, with the recipe it recorded and not ended (a completed, early-stopped or frozen run is
    continued into a new run with ``--load``)."""
    name, _, run_id = args.resume.strip('/').rpartition('/')
    if not name or not run_id:
        raise SystemExit(f"--resume {args.resume}: name the run NAME/RUN")
    if name != args.name:
        raise SystemExit(f"--resume {args.resume}: a run of {name}, not of --name {args.name}")
    if args.run_id not in (None, run_id):
        raise SystemExit(f"--resume {args.resume} and --run-id {args.run_id} name two runs")
    stored = None
    if team is not None:
        stored = store.Run(name, run_id)
        row = store.run_row(stored)
        if row is None:
            raise SystemExit(f"--resume {args.resume}: no such run in the store")
        if row['status'] != store.OPEN:
            raise SystemExit(f"--resume {args.resume}: the run is sealed (it ended); continue it into a new run with "
                             f"--load {args.resume}")
        out_dir = stored.path
    else:
        out_dir = registry.run_dir(name, run_id, models)
    try:
        record = json.loads((out_dir / 'run.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise SystemExit(f"--resume {args.resume}: no run.json in {out_dir} ({error}): nothing recorded to resume; "
                         f"start the run again") from None
    if not record.get('manifest'):
        raise SystemExit(f"--resume {args.resume}: {out_dir / 'run.json'} records no recipe (a lab run from before "
                         f"manifests): start the run again")
    status = run_status(out_dir)
    if status in ('completed', 'early_stop', 'frozen'):
        raise SystemExit(f"--resume {args.resume}: the run ended ({status}); continue it into a new run with "
                         f"--load {out_dir}")
    ckpt = out_dir / registry.CHECKPOINT_NAME
    return Resume(out_dir, stored, record, ckpt if ckpt.is_file() else None)


def keep_metrics(out_dir: Path, iteration: int):
    """``metrics.jsonl`` cut back to the iterations a resumed checkpoint holds (none: removed)."""
    path = out_dir / 'metrics.jsonl'
    if not path.is_file():
        return
    kept = [line for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip() and json.loads(line).get('iteration', 0) <= iteration]
    if kept:
        path.write_text('\n'.join(kept) + '\n', encoding='utf-8')
    else:
        path.unlink()


def judge_teachers(args, teacher_files: Optional[dict], rehearsed: Optional[list], weights: dict) -> dict:
    """The teachers' health for ``run.json``'s ``teacher_health`` (``teachers``: each key's teacher of the teacher
    term, a key of weight 0 left out; ``rehearse``: the rehearsed keys' recorded teachers), judged by their trainings'
    metrics (``lab.health.check_teachers``, ``check_cache``) and printed a line each; a checkpoint taken after a
    collapse, or one whose health cannot be judged (no training metrics), is refused unless
    ``--allow-unhealthy-teacher`` names its key.  Kept beside the manifest, not in it: a verdict is derived (the
    teacher's SHA-1 in ``networks.teachers`` pins the teacher), and the gate runs again on ``--resume``."""
    allowed = list(args.allow_unhealthy_teacher)
    used = {key: path for key, path in (teacher_files or {}).items() if weights.get(key, 1.0) != 0}
    try:
        health.check_allowed(allowed, [*used, *(rehearsed or [])])
        teachers = (health.check_teachers(used, allowed, 'lab.train', refuse_unjudged=True) if used else None)
        rehearse = (health.check_cache(args.rehearse, rehearsed, allowed, '--rehearse', refuse_unjudged=True)
                    if args.rehearse else None)
    except health.Unhealthy as error:
        raise Refused(str(error)) from None
    return {'teachers': teachers, 'rehearse': rehearse, 'allowed': allowed}


def write_run_health(out_dir: Path, parallel: int = 8, states_dir=None,
                     watcher: Optional[watch.Watcher] = None) -> dict:
    """The finished run's health (``lab.health.judge_run``: its numbered checkpoints and its final one), with its
    families' probes played on its final and last healthy checkpoints (``lab.health.probe_run``, 2.0.3.0: Aquamentus
    at 7x2a with 1 heart and no bomb) and the watch's verdicts (``lab.watch``, from the metrics ``watcher`` held, its
    final ``HEALTH:`` line printed), written into it as ``health.json`` and printed.  Whatever fails here is printed
    and the run is sealed all the same (it stays without ``health.json``, or a probe that failed without its result;
    its teachers' consumers judge it again from its metrics)."""
    try:
        series = watcher.series() if watcher is not None else None
        judged = health.judge_run(out_dir, series=series)
        judged = health.probe_run(out_dir, judged, parallel, states_dir,
                                  log=lambda text: print(f"[lab] {text}", flush=True))
        if series is not None:
            watched = watch.watch_run(out_dir, series, judged)
            judged['watch'] = watch.keyed(watched)
            print(watch.line(watched, judged['final']), flush=True)
            report_health(watch.record(watched, judged['final']))
        path = health.write_health(out_dir, judged)
        print('[lab] health: ' + health.report(judged).replace('\n', '\n[lab] health: '), flush=True)
    except Exception as error:  # pylint: disable=broad-except
        print(f"[lab] health: not judged ({type(error).__name__}: {error})", flush=True)
        return {'verdict': 'unjudged', 'last_healthy': None}
    print(f"[lab] health: written to {path}", flush=True)
    return judged


def training_settings(args, cfg: PPOConfig, tried, steps_per_env: int, recurrent: bool, teacher_weights: dict,
                      switches: Optional[dict] = None) -> dict:
    """The manifest's ``training``: what the run trains with besides its tasks, data and networks."""
    teacher = None
    if args.teacher_coeff > 0 or args.mode == 'imitate':
        teacher = {'coeff': args.teacher_coeff, 'hold': args.teacher_hold, 'fade': args.teacher_fade,
                   'value_coeff': args.teacher_value_coeff, 'weights': teacher_weights}
        # Only when set: ``training.teacher`` of a run without one reads as before Stage52.  (``arguments`` holds every
        # flag, so a run started before ``--teacher-floor`` and ``--vf-coeff`` existed resumes with ``--except
        # teacher_floor,vf_coeff``: refused loudly without it, never silently.)
        if args.teacher_floor > 0:
            teacher['floor'] = args.teacher_floor
    sampling = {'kind': args.sampling}
    if args.sampling == 'need':
        sampling.update(target=args.need_target, floor=args.need_floor, window=args.need_window,
                        target_for=sorted(args.need_target_for))
    rehearse = None
    if args.rehearse:
        cache = Path(args.rehearse) / 'cache.json'
        rehearse = {'cache': manifest.label(args.rehearse), 'cache_json_sha256': manifest.file_sha256(cache),
                    'keys': args.rehearse_keys, 'rows': args.rehearse_rows, 'coeff': args.rehearse_coeff}
        if args.rehearse_value_coeff > 0:       # absent while off: an older run's recipe reads the same
            rehearse['value_coeff'] = args.rehearse_value_coeff
    return {'mode': args.mode, 'actor': args.actor if args.mode == 'imitate' else 'student',
            'iterations': args.iterations, 'parallel': args.parallel, 'steps_per_env': steps_per_env,
            'ppo': when_set(cfg.to_dict()), 'aux': list(args.aux), 'try_others': tried,
            'bptt': args.bptt if recurrent else None, 'teacher': teacher, 'sampling': sampling, 'rehearse': rehearse,
            'stop': None if args.stop_success is None else {'success': args.stop_success,
                                                            'patience': args.stop_patience},
            'curriculum': not args.no_curriculum,
            # How the rollouts' network is served (``nets.serve.serve_mode``: CUDA graphs since Nov 25, round40.md
            # "Where a teacher's time goes"): the same actions within float tolerance; a manifest without it is an
            # older run, served eagerly (a resume only notes it: unknown there).
            'serve': serve_mode(),
            # The update's switches (Perf56, docs/performance.md "Where a lab training's time goes"): a run that
            # inherits one from its shell differs (``TRIFORCE_PPO_SYNC=1`` is another training: each rollout acts with
            # the updated weights). A manifest without them is an older run: two forwards a minibatch, the plain draw.
            'switches': switches or update_switches()}


def card_setup(args, network, training: dict, teacher_files: Optional[dict],
               rehearsed: Optional[list]) -> Optional[dict]:
    """What the graphics memory of this training is on record by (``gpu.setup``): everything it holds there follows from
    these.  Not which rooms, seeds, weights or how many iterations: a teacher answers for another of the same size."""
    if args.device != 'cuda':
        return None
    config = network.config.to_dict()
    files = {key: sorted(Path(path).stat().st_size for path in set(paths_)) for key, paths_ in
             (('teachers', (teacher_files or {}).values()), ('demos', args.demos or ()))}
    rehearse = training['rehearse'] and {'rows': args.rehearse_rows, 'keys': len(rehearsed),
                                         'card': flag(CARD_ENV, True), 'values': args.rehearse_value_coeff > 0,
                                         'cache': training['rehearse']['cache_json_sha256']}
    parts = {'network': config, 'games': args.parallel, **files, 'rehearse': rehearse,
             'ppo': {key: training['ppo'].get(key) for key in ('target_steps', 'minibatches', 'sil_capacity', 'search')},
             **{key: training[key] for key in ('mode', 'actor', 'steps_per_env', 'aux', 'try_others', 'bptt', 'serve',
                                               'switches')},
             'teacher': training['teacher'] is not None, 'sampling': training['sampling']['kind']}
    served = training['serve']['forward'] if isinstance(network, LabNet) else None
    return gpu.setup(f"lab training, {network_name(config, served)}, {args.parallel} games", parts,
                     (*gpu.TRAIN_CODE, 'lab/auxiliary.py', 'lab/collect.py', 'lab/rehearse.py', 'lab/train.py'))


def update_switches(level: int = 0, deterministic: bool = False) -> dict:
    """``training.switches``: ``ppo.sync_rollouts``, ``ppo.shared_heads``, ``lab.rehearse``'s staged draws, and, only
    when on (a manifest without them reads as before), the lean update's ``level`` and the deterministic kernels
    (``triforce.lean``)."""
    return {'sync': sync_rollouts(), 'shared_heads': shared_heads(), 'rehearse_staged': flag(STAGED_ENV, True),
            **({'lean': level} if level else {}), **({'deterministic': True} if deterministic else {})}


def update_choice(args, resume: Optional['Resume']) -> dict:
    """The lean update's level this run asks for, and whether that update runs on deterministic kernels: the shell's
    (``TRIFORCE_PPO_LEAN``, ``TRIFORCE_PPO_DETERMINISTIC``), or for a resumed run the ones it recorded, whatever the
    shell sets (said when they differ) unless ``--except training.switches`` lets the resume change them."""
    asked = {'lean': lean.requested(), 'deterministic': flag(lean.DETERMINISTIC_ENV, True)}
    if resume is None or 'training.switches' in args.except_:
        return asked
    recorded = resume.record['manifest']['training'].get('switches') or {}
    own = {'lean': recorded.get('lean', 0), 'deterministic': bool(recorded.get('deterministic'))}
    if own != asked and (lean.LEAN_ENV in os.environ or lean.DETERMINISTIC_ENV in os.environ):
        print(f"[lab] update: the resumed run's own switches ({own}), not this shell's ({asked}); --except "
              f"training.switches changes them", flush=True)
    return own


def lean_level(network, mode: str, wanted: int) -> int:
    """The lean update's level this run trains at: ``wanted``, or below it, with a line that says why, for a network or
    a mode it is not proven for."""
    level, why = lean.level_for(network, wanted) if mode == 'ppo' else (0, f'--mode {mode} is not proven')
    if level < wanted:
        print(f"[lab] update: lean level {level}, not {wanted}: {why}", flush=True)
    return level


def switches_text(switches: dict) -> str:
    """The update's switches for its log's start (``[lab] update: ...``)."""
    return ', '.join([
        'each rollout after the update (TRIFORCE_PPO_SYNC=1)' if switches['sync'] else 'the rollout beside the update',
        'one forward a minibatch' if switches['shared_heads'] else 'two forwards a minibatch (TRIFORCE_PPO_SHARED_HEADS=0)',
        'staged rehearsal draws' if switches['rehearse_staged'] else 'plain rehearsal draws (TRIFORCE_REHEARSE_STAGED=0)',
        *([f"lean level {switches['lean']} (TRIFORCE_PPO_LEAN)"] if switches.get('lean') else []),
        *(['deterministic kernels (TRIFORCE_PPO_DETERMINISTIC)'] if switches.get('deterministic') else [])])


def serving_text(network, served: dict) -> str:
    """How the run's rollouts get their actions, for its log's start (``[lab] serving: ...``)."""
    if not isinstance(network, LabNet):
        return "the Rust actor plays the network (nothing served)"
    if served['forward'] == 'graphs':
        extra = ', no hit logits answered' if served.get('hits') is False else ''
        return (f"CUDA graphs on {served['device']}, each batch size captured at the first rollout{extra} "
                "(TRIFORCE_SERVE_GRAPHS=0 serves eagerly)")
    return f"the eager forward on {served['device']}"


def cli(argv=None) -> int:
    """``python -m triforce.lab.train`` (a job: ``triforce job run -- ...``): trains, then exits 0, ``EXIT_INTERRUPTED``
    when the run was interrupted (SIGTERM, the queue's stop: its checkpoint and summary saved, ``--resume`` continues
    it) or stopped before training started, ``EXIT_FROZEN`` when it stopped frozen on the KL rollback (the module
    docstring), ``gpu.OVER_BUDGET_CODE`` when it needed more graphics memory than its job asked for, 2 when refused
    (``recipe.Refused``: the message says what to change)."""
    interrupt_on_sigterm()
    try:
        out_dir = main(argv)
    except KeyboardInterrupt:
        print("[lab] stopped before training started", flush=True)
        return EXIT_INTERRUPTED
    except Refused as error:
        print(f"python -m triforce.lab.train: refused: {error}", file=sys.stderr, flush=True)
        return 2
    except Exception as error:
        over = gpu.over_budget(error)
        if over is None:
            raise
        print(f"[lab] graphics memory: {over}", file=sys.stderr, flush=True)
        return gpu.OVER_BUDGET_CODE
    return {'interrupted': EXIT_INTERRUPTED, 'frozen': EXIT_FROZEN}.get(run_status(out_dir), 0)


def main(argv=None) -> Path:
    # pylint: disable=too-many-locals, too-many-statements, too-many-branches
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parse_args(argv)
    # Its learner uses the GPU beside the rollouts' server: the server captures its CUDA graphs only during the first
    # rollout, while the learner waits for it (``nets.serve.learner_process``).
    learner_process(graphs=True)
    gpu.hold()          # the job's graphics memory (``triforce job run --vram``), before anything is on the card
    group = expand_group(args)
    sources = apply_network(args, group)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    registry.use_team(args.team, args.models_dir)
    models = registry.models_root(args.models_dir)
    team = registry.team_in_use(args.models_dir)
    resume = find_resume(args, team, models) if args.resume else None
    choice = update_choice(args, resume)
    shares = {**(group.shares if group is not None else {}),
              **{k: float(w) for k, _, w in (s.partition('=') for s in args.shares)}}
    data = data_options(args.data)
    families = parse_families(args.families, args.parallel, shares, args.state_route,
                              curriculum=not args.no_curriculum, states_dir=args.states_dir,
                              others=group.rooms_elsewhere if group is not None else (), data=data)
    # The fitted table the seed resets draw hearts and bombs from (2.0.3.0): refused before the job waits when it is
    # not the one the tasks name, and the doors that keep the old draws listed (`triforce.inputs.check_arrival_table`).
    # Seeds on unfitted heart rows: refused, or stated when the run allows them (`inputs.check_unfitted_hearts`).
    for family in families:
        try:
            fallback = check_arrival_table(family.config, args.states_dir)
            check_unfitted_hearts(family.config, args.states_dir, log=lambda line: print(f"[lab] {line}", flush=True))
        except MissingInput as error:
            raise SystemExit(f"{family.key}: {error}") from None
        if fallback:
            print(f"[lab] {family.key}: {len(fallback)} seed doors keep the hp and bombs draws: "
                  + '; '.join(f"{door} ({why})" for door, why in fallback.items()), flush=True)
    keys = [f.key for f in families]
    check_routes(families, args.state_route, args.all_routes)
    check_warm_start(families, args.allow_warm_start)
    check_clips_off(families, args.allow_clips_off)
    check_obs_agree(families)
    try:
        declared = [] if args.no_task_demos else [task_demos(family.config, demos_folder(data)) for family in families]
    except MissingInput as error:
        raise SystemExit(str(error)) from None
    missing = [path for path in args.demos or () if not Path(path).is_file()]
    if missing:
        raise SystemExit(f"--demos {', '.join(missing)}: no such file")
    args.demos, args.demo_coeff, demo_groups = demo_recipe(declared, args.demos, args.demo_coeff)
    steps_per_env = max(1, args.steps_per_update // args.parallel)
    total = args.iterations * steps_per_env * args.parallel

    # The network: a resumed run's own checkpoint (weights, optimizer, counters, the need sampler), else --load's,
    # else a fresh one of --arch.
    start_iteration = start_steps = 0
    optimizer_state, lab_state = None, {}
    if resume is not None and resume.checkpoint is not None:
        network, checkpoint = registry.load_model(resume.checkpoint)
        registry.check_forms(checkpoint, resume.checkpoint, [f.config for f in families])
        source, parent = resume.record.get('source'), resume.record.get('parent')
        repaired = resume.record.get('repair')
        start_iteration, start_steps = int(checkpoint['iterations']), int(checkpoint['steps'])
        optimizer_state, lab_state = checkpoint.get('optimizer'), checkpoint.get('lab') or {}
        if start_iteration >= args.iterations:
            raise SystemExit(f"--resume {args.resume}: its checkpoint is at iteration {start_iteration} of "
                             f"{args.iterations}: nothing left to train")
    else:
        network, source, parent, repaired = initial_network(args, models, families)
    check_network_reads(network, families)
    check_demos(network, families, args.demos)
    rehearsed = None
    if args.rehearse:
        names = json.loads((Path(args.rehearse) / 'cache.json').read_text(encoding='utf-8'))['keys']
        rehearsed = args.rehearse_keys if args.rehearse_keys is not None else [k for k in names if k not in keys]
        check_rehearsal(network, args.rehearse, rehearsed)
    tried = parse_try_others(args.try_others)
    recurrent = getattr(network, 'recurrent', False)
    if recurrent and steps_per_env % args.bptt:
        raise SystemExit(f"steps per env ({steps_per_env}) must be a multiple of --bptt ({args.bptt})")
    if args.demos and (recurrent or args.mode != 'ppo'):
        raise SystemExit("--demos is for --mode ppo with a network without memory (demonstration rows are no "
                         "sequences)")
    recorded_seed = (resume.record['manifest'].get('seeds') or {}).get('seed') if resume is not None else None
    if resume is not None and args.seed is not None and args.seed != recorded_seed:
        raise SystemExit(f"--resume {args.resume}: the run's seed is {recorded_seed}, not --seed {args.seed}")
    seed = (recorded_seed if recorded_seed is not None else args.seed if args.seed is not None
            else int.from_bytes(os.urandom(4), 'little'))
    pool_seed = seed + RESUME_SEED_STRIDE * start_iteration
    # Rehearsal: the rows held are drawn with the seed the run started with (its --seed, else 0, as always; a resume
    # without --seed keeps the started run's rows), its minibatch draws from there plus the resumed iteration's stride
    # (fresh draws, not the first iterations' again).
    started = (resume.record.get('args') or {}).get('seed') if resume is not None else args.seed
    rehearse_seeds = {'rows': started or 0, 'draws': (started or 0) + RESUME_SEED_STRIDE * start_iteration}
    cfg = PPOConfig(target_steps=steps_per_env * args.parallel, learning_rate=args.learning_rate,
                    ent_coeff=args.ent_coeff, num_epochs=args.epochs, vf_coeff=args.vf_coeff,
                    demo_bc_coeff=args.demo_coeff if args.demos else 0.0,
                    rollback_lr_factor=args.rollback_lr_factor, rollback_lr_clean=args.rollback_lr_clean)
    wants_teachers = args.teacher_coeff > 0 or args.mode == 'imitate'
    overrides = dict(item.split('=', 1) for item in args.teacher)
    weights = {k: float(w) for k, _, w in (item.partition('=') for item in args.teacher_weight)}
    unknown = sorted(set(weights) - set(keys))
    if wants_teachers and unknown:
        raise SystemExit(f"--teacher-weight {unknown}: not in --families")
    teacher_files = ({key: str(path) for key, path in teacher_paths(keys, models, overrides, args.state_route).items()}
                     if wants_teachers else None)
    teacher_health = judge_teachers(args, teacher_files, rehearsed, weights)
    level = lean_level(network, args.mode, choice['lean'])
    deterministic = level > 0 and choice['deterministic']
    if deterministic:
        lean.use_deterministic_kernels()
    recipe = build_recipe(args, families, network, group=group, envs={f.key: f.envs for f in families},
                          source=source, teachers=teacher_files, demos=args.demos or (), demo_groups=demo_groups,
                          training=training_settings(args, cfg, tried, steps_per_env, recurrent, weights,
                                                     update_switches(level, deterministic)),
                          seeds={'seed': seed, 'pools': pool_seed}, sources=sources)
    if args.same_recipe_as:
        check_same(recipe, read_reference(args.same_recipe_as), args.except_,
                   f"--same-recipe-as {args.same_recipe_as}")
    if resume is not None:
        check_same(recipe, resume.record['manifest'], args.except_, f"--resume {args.resume} (its recorded recipe)")
    announce('train', work(train_steps=total - start_iteration * steps_per_env * args.parallel), f'lab-{args.name}',
             card_setup(args, network, recipe['training'], teacher_files, rehearsed))

    stored = None
    if resume is not None:
        run_id, root = resume.out_dir.name, resume.out_dir.parent.parent
        if resume.stored is not None:
            stored = store.resume_run(resume.stored)
        print(f"[lab] resuming {args.resume} at iteration {start_iteration} of {args.iterations} ({start_steps} "
              f"steps)" if resume.checkpoint is not None else
              f"[lab] resuming {args.resume}: no checkpoint was saved; it starts over", flush=True)
    elif team is not None:      # a store team plays: the run is the store's, sealed when the training ends
        loaded = store.run_of_path(source) if source else None
        stored = store.allocate_run(args.name, args.run_id, parent=loaded, origin='lab', team=team,
                                    parent_sha1=parent['sha1'] if loaded else None)
        run_id, root = stored.name, paths.runs_dir()
        print(f"[lab] store run {stored.identity} (open until the training ends)", flush=True)
    else:
        run_id, root = args.run_id or registry.new_run_id(), models
    out_dir = registry.run_dir(args.name, run_id, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    identity = f'{args.name}/{run_id}'
    # run.json before anything trains, so a run stopped at any point is one --resume accepts.
    if resume is None:
        run = {'args': {key: value for key, value in vars(args).items() if key != 'team' or value},
               'command': ['python', '-m', 'triforce.lab.train', *argv], 'name': args.name, 'run_id': run_id,
               'group': None if group is None else group.name, 'families': keys,
               'envs': {f.key: f.envs for f in families}, 'arch': nets.arch_of(network.config.to_dict()),
               'parameters': network.parameter_count(), 'model_config': network.config.to_dict(),
               'ppo_config': cfg.to_dict(), 'source': source, 'parent': parent, 'repair': repaired,
               'teachers': teacher_files,
               'teacher_ids': None, 'teacher_health': teacher_health,
               'demos': manifest.demo_entries(args.demos or (), demo_groups), 'manifest': recipe}
    else:
        run = resume.record
        entry = {'iteration': start_iteration, 'steps': start_steps, 'job': recipe['job'],
                 'commit': recipe['code']['commit'], 'timing': recipe['code']['timing'], 'math': recipe['math'],
                 'seeds': recipe['seeds'], 'time': round(time.time(), 1),
                 # What --except let this resume change from the recorded recipe (``manifest.same_recipe``'s
                 # differences, all excepted once ``check_same`` passed): the rest trains under these.
                 'except': list(args.except_),
                 'changed': [{'path': d['path'], 'was': d['b'], 'now': d['a']}
                             for d in manifest.same_recipe(recipe, resume.record['manifest'])[0]],
                 'rehearse_seeds': rehearse_seeds if args.rehearse else None,
                 'teacher_health': teacher_health}
        summary_path = out_dir / 'train_summary.json'
        if summary_path.is_file():
            entry['previous'] = json.loads(summary_path.read_text(encoding='utf-8'))
            summary_path.unlink()
        run.setdefault('resumes', []).append(entry)
        keep_metrics(out_dir, start_iteration)
    write_json_atomic(out_dir / 'run.json', run, default=str)
    if stored is None and resume is None:      # a store run's families find it through a team's slots, not links
        link_families(root, args.name, run_id, keys)
    with logged_job(f'lab-{args.name}', KIND, RunLog.runs(keys, run_id, out_dir, total, args.iterations),
                    args.logs_dir, work=work(train_steps=total), families=keys, run_dir=str(out_dir),
                    mode=args.mode) as plan:
        interrupt_on_sigterm()  # SIGTERM waits for an iteration's metrics (interrupts_held); logged_job restores it
        served = recipe['training']['serve']['forward'] if isinstance(network, LabNet) else None
        log = RunLog(plan, keys, run_id, (network_name(network.config.to_dict(), served),
                                          sum(f.envs for f in families), lookahead_text(tried)))
        aux_losses = [AuxLoss.parse(text) for text in args.aux]
        sampler = None
        if args.sampling == 'need':
            targets = (NeedSampler.teacher_targets(keys, REFERENCE) if args.need_target == 'teacher'
                       else {key: float(args.need_target) for key in keys})
            for key, _, value in (item.partition('=') for item in args.need_target_for):
                if key not in targets:
                    raise SystemExit(f"--need-target-for {key}: not in --families")
                targets[key] = float(value)
            sampler = NeedSampler(targets, args.need_floor, args.need_window)
            if lab_state.get('sampler'):
                sampler.restore(lab_state['sampler'])
        teachers = None
        if wants_teachers:
            teachers = Teachers(keys, args.device, models, overrides, weights, args.state_route,
                                configs={f.key: f.config for f in families})
            run['teacher_ids'] = teachers.identities
            write_json_atomic(out_dir / 'run.json', run, default=str)
        rehearsal = None
        if level >= 2:
            network.link_only = True
        if args.rehearse:
            rehearsal = Rehearsal(Path(args.rehearse), rehearsed, args.rehearse_rows, seed=rehearse_seeds['rows'],
                                  draw_seed=rehearse_seeds['draws'], reads=network_reads(network) if level else None,
                                  values=args.rehearse_value_coeff > 0)
            if level >= 2:
                rehearsal.number_grids(args.device)
            print(f"[lab] rehearsal: {rehearsal.rows:,} rows of {len(rehearsed)} keys from {args.rehearse} "
                  f"(weight {args.rehearse_coeff}"
                  + (f", their values {args.rehearse_value_coeff})" if args.rehearse_value_coeff else ')'), flush=True)
        curricula = {}
        continuing = resume is not None and resume.checkpoint is not None
        for family in families:
            task_dir = out_dir / 'tasks' / family.key
            # A resumed run keeps each task's curriculum progress (<run>/tasks/<key>/curriculum.json, written on
            # every change); a run started (or started over) begins it fresh.
            spec, _ = curriculum_spec(argparse.Namespace(no_curriculum=args.no_curriculum, curriculum=None,
                                                         curriculum_fraction=None, curriculum_threshold=None,
                                                         curriculum_unrecorded='resume' if continuing else None),
                                      family.config, task_dir, continued=task_dir if continuing else None)
            curricula[family.key] = spec
        (out_dir / 'tasks').mkdir(exist_ok=True)
        for family in families:
            (out_dir / 'tasks' / family.key).mkdir(parents=True, exist_ok=True)
        ppo = PPO(cfg, device=args.device, optimizer_state=optimizer_state)
        ppo.restore_lr(lab_state.get('lr'))     # a resumed run's learning rate as its rollbacks left it
        ppo.aux_losses = aux_losses
        ppo.rehearsal = rehearsal
        ppo.rehearsal_coeff, ppo.rehearsal_value_coeff = args.rehearse_coeff, args.rehearse_value_coeff
        ppo.lean = level
        if args.demos:
            ppo.demo_batch = load_demos(args.demos)
            ppo.demo_weights = row_weights(args.demos, demo_groups)
            drawn = 'every row alike' if demo_groups is None else f'{len(set(demo_groups))} groups, equal shares'
            print(f"[lab] demonstrations: {ppo.demo_batch[2].shape[0]} rows from {', '.join(args.demos)} "
                  f"(weight {args.demo_coeff}; {drawn})", flush=True)
        reads = frozenset().union(network_reads(network), *(
            network_reads(teachers.networks[key]) for key in keys if teachers is not None and teachers.weights[key]))
        collector = MultiCollector(families, out_dir, steps_per_env, cfg.gamma, cfg.lam, seed=pool_seed,
                                   states_dir=args.states_dir, curricula=curricula, teachers=teachers,
                                   actor=args.actor if args.mode == 'imitate' else 'student', tried=tried,
                                   chunk_length=args.bptt, sampler=sampler, lean=level, reads=reads,
                                   # Not with the need sampler: it makes new buffers as its shares move, and locking
                                   # their pages each time costs more than the faster copy saves.
                                   pinned=bool(level) and args.device == 'cuda' and sampler is None,
                                   keep_aux=tuple(sorted({s.output for s in aux_losses if s.target in JUDGED})))
        stopper = FamilyStop(args, collector, steps_per_env) if args.stop_success is not None else None
        arch = nets.arch_of(network.config.to_dict())
        print(f"[lab] {args.name} run={run_id} dir={out_dir} arch={arch} "
              f"parameters={network.parameter_count():,} envs={collector.shares} mode={args.mode}", flush=True)
        print(f"[lab] serving: {serving_text(network, recipe['training']['serve'])}", flush=True)
        print(f"[lab] update: {switches_text(recipe['training']['switches'])}", flush=True)
        logger = MetricsLogger(str(out_dir))
        watcher = watch.Watcher(out_dir)    # each numbered checkpoint's HEALTH: line (HealthWatch)
        state = {'iteration': start_iteration, 'steps': start_steps, 'metrics': {}, 'stopped_early': False,
                 'frozen': None, 'rollout_steps': 0.0, 'rollout_seconds': 0.0}

        def save():
            registry.save_checkpoint(args.name, run_id, network, ppo.optimizer, iterations=state['iteration'],
                                     steps=state['steps'], metrics=state['metrics'], root=root,
                                     extra={'families': keys, 'lab': {
                                         'mode': args.mode, 'source': source, 'lr': ppo.lr_state(),
                                         'sampler': None if sampler is None else sampler.state(),
                                         # What no later judgement may take for untrained again (``triforce.repair``).
                                         **({'repaired': repaired['repaired']} if 'repaired' in (repaired or {}) else {})}},
                                     split_swing=registry.split_trained(f.config for f in families))

        def on_iteration(result: IterationResult):
            iteration = start_iteration + result.iteration
            state['iteration'], state['steps'] = iteration, result.total_steps
            metrics = {**result.rollout.summary(), **result.stats, **collector.serve_stats,
                       **collector.family_metrics()}
            if rehearsal is not None and rehearsal.placed != run.get('rehearsal_placed'):
                run['rehearsal_placed'] = rehearsal.placed
                write_json_atomic(out_dir / 'run.json', run, default=str)
            if torch.cuda.is_available():       # the learner's and the served copy's memory (torch's cache, graphs)
                metrics['charts/gpu_reserved_gb'] = torch.cuda.memory_reserved() / 2 ** 30
                metrics['charts/gpu_peak_reserved_gb'] = torch.cuda.max_memory_reserved() / 2 ** 30
            stop = stopper is not None and stopper.update(network, iteration, metrics)
            state['metrics'] = metrics
            state['rollout_steps'] += metrics.get('rollout/steps', 0.0)
            state['rollout_seconds'] += metrics.get('charts/rollout_seconds', 0.0)
            with interrupts_held():             # a SIGTERM waits for the line of metrics
                logger.log(iteration, result.total_steps, metrics)
            watcher.add(iteration, metrics)
            log.progress(iteration, args.iterations, result.total_steps, total, metrics, ppo.teacher_coeff)
            per_family = ' '.join(f"{k}={metrics.get(f'family/{k}/success_rate', float('nan')):.2f}" for k in keys)
            print(f"[lab] iter={iteration} steps={result.total_steps} {per_family} "
                  + format_summary(metrics), flush=True)
            ppo.teacher_coeff = teacher_coeff(args, iteration + 1)
            if iteration % args.save_every == 0:
                save()
            checked = bool(args.checkpoint_every and iteration % args.checkpoint_every == 0)
            if checked:
                save()
                registry.snapshot_checkpoint(registry.checkpoint_path(args.name, run_id, root), iteration,
                                             args.checkpoint_keep)
                watcher.checkpoint(iteration)
            if stop:
                state['stopped_early'] = True
                return False
            frozen = watcher.frozen(iteration, judged=checked)
            if frozen and not args.no_frozen_stop:
                state['frozen'] = frozen
                print(f"[lab] stopping at iteration {iteration} of {args.iterations}: {frozen} (lab.health; "
                      f"--no-frozen-stop trains on)", flush=True)
                return False
            if frozen and state['frozen'] is None:
                print(f"[lab] {frozen}; the training goes on (--no-frozen-stop)", flush=True)
            state['frozen'] = frozen
            return True

        began = time.time()
        status = 'completed'
        remaining = args.iterations - start_iteration
        train_seed = seed + start_iteration if args.seed is not None or resume is not None else None
        log.start(target_steps=total, target_iterations=args.iterations, steps_per_update=cfg.target_steps,
                  start_iteration=start_iteration, start_steps=start_steps, parallel=args.parallel,
                  device=args.device, run_dir=str(out_dir), stop_success=args.stop_success, families=keys,
                  mode=args.mode, arch=arch, parameters=network.parameter_count(), envs=collector.shares,
                  group=None if group is None else group.name)
        try:
            ppo.teacher_coeff = teacher_coeff(args, start_iteration + 1)
            ppo.teacher_value_coeff = args.teacher_value_coeff
            if args.mode == 'ppo':
                ppo.train(network, collector, remaining, callback=on_iteration, start_steps=start_steps,
                          seed=train_seed, collector=collector)
            else:
                optimizer = ppo.setup_optimizer(network)
                ppo.total_steps = start_steps
                for iteration in range(1, remaining + 1):
                    collector.start(network)
                    collector.take()
                    rollout = collector.ready(network, ppo.device)
                    stats = imitate(network, optimizer, collector.buffer.flatten(ppo.device), cfg,
                                    args.teacher_value_coeff, aux_losses)
                    ppo.total_steps += collector.buffer.rows
                    if on_iteration(IterationResult(iteration, ppo.total_steps, rollout, stats)) is False:
                        break
        except KeyboardInterrupt:
            status = 'interrupted'
        except BaseException as error:
            log.end('error', message=f"{type(error).__name__}: {error}", iterations=state['iteration'],
                    steps=state['steps'])
            print(f"[lab] {identity} failed at iteration {state['iteration']}; continue it with --resume {identity} "
                  f"(the same command line)", flush=True)
            raise
        finally:
            collector.close()
            if state['iteration'] > start_iteration:    # before the logger: its thread's error surfaces as it closes
                save()
            logger.close()
        frozen = state['frozen'] is not None and not args.no_frozen_stop and status == 'completed'
        status = 'early_stop' if state['stopped_early'] else 'frozen' if frozen else status
        summary = {'status': status, 'iterations': state['iteration'], 'steps': state['steps'],
                   'start_iteration': start_iteration, 'wall_seconds': round(time.time() - began, 1)}
        if frozen:
            summary['frozen'] = state['frozen']
        # The run's steps a second (round40.md "Steps a second on record"): its mean over this process's wall time,
        # and the rollouts' alone (their steps over their seconds).
        summary['steps_per_second'] = round((state['steps'] - start_steps) / summary['wall_seconds'], 1) \
            if summary['wall_seconds'] > 0 else None
        summary['rollout_steps_per_second'] = round(state['rollout_steps'] / state['rollout_seconds'], 1) \
            if state['rollout_seconds'] > 0 else None
        log.end(status, iterations=state['iteration'], steps=state['steps'], wall_seconds=summary['wall_seconds'])
        write_json_atomic(out_dir / 'train_summary.json', summary)
        print(f"[lab] {status}: {summary}", flush=True)
    if status == 'interrupted' or not (out_dir / registry.CHECKPOINT_NAME).is_file():
        print(f"[lab] {identity} stays open: continue it with --resume {identity} (the same command line)",
              flush=True)
        return out_dir
    judged = write_run_health(out_dir, args.parallel, args.states_dir, watcher)
    if stored is not None:
        sealed = store.seal_run(stored)
        store.record_summary('train', stored.identity, run=stored.identity, team=team['name'],
                             result={'status': status, 'iterations': summary['iterations'],
                                     'health': judged['verdict'], 'last_healthy': judged['last_healthy']})
        print(f"[lab] sealed store run {stored.identity} (sha1 {sealed['sha1']})", flush=True)
    if status == 'frozen':
        print(f"[lab] {identity} ended frozen at iteration {summary['iterations']} of {args.iterations}: "
              f"{state['frozen']}", flush=True)
    return out_dir


if __name__ == '__main__':
    sys.exit(cli())

"""Train one specialist with PPO (design §7.1).

    python -m triforce.train --specialist stalfos-keese-gel [--load CKPT] [--parallel N] [--threads N]
        [--iterations N] [--steps-per-update N] [--device cuda|cpu] [--run-id ID] [--models-dir DIR]
        [--stop-success RATE [--stop-patience N]] [--curriculum TRAJECTORIES_DIR] [--events JSONL | --logs-dir DIR]
        [--ent-coeff C] [--ent-anneal SHARE] [--shaping-anneal N] [--best-of-n RUNS [--best-keep K] [--best-every N]
        [--best-coeff C] [--best-parallel P]] [--demos FILE... [--demo-coeff C]] [--no-task-demos]
        [--sil-coeff C [--sil-value-coeff B] [--sil-capacity ROWS]]
        [--search JSON [--search-coeff C]] [--plr [--plr-beta B] [--plr-rho R] [--plr-uniform U]]
        [--ppg [--ppg-every N] [--ppg-aux-epochs E] [--ppg-clone-coeff C]]

Each iteration collects ``--steps-per-update`` env steps, split across ``--parallel`` envs of one native
``EnvPool`` (``--threads`` worker threads, default ``min(parallel, cpu count)``; results do not depend on the
thread count): one ``EnvPool.rollout`` call in which the network's Rust copy acts inside the pool
(``ppo.Collector``, docs/rust-actor.md).  Then one PPO update on ``--device``.  Output goes
to ``<models>/<specialist>/<run-id>/``: ``ckpt.pt`` (see ``registry``), ``metrics.jsonl``, ``tb/``
(TensorBoard), ``run.json`` (arguments and configs) and ``train_summary.json`` (``status`` completed | early_stop |
interrupted, total and this run's iterations/steps, early stop, wall time).  Training into an existing run dir first
moves the earlier training's files to ``<run>.prev-N`` (``set_aside_previous``); only a same-dir ``--load``
continuation keeps its checkpoint, curriculum and ``metrics.jsonl`` (appended to).  An interrupted run (SIGINT, or
SIGTERM from the command line) still saves its checkpoint and summary but exits 130, so a driver never mistakes it for
a finished fixed-budget run.  ``--stop-success`` proposes a stop once the start-state-balanced success rate of the
per-start cohorts (``balanced_success_rate``, see ``EarlyStop``) stays at or above the threshold for
``--stop-patience`` consecutive iterations (never before a budget failure could have been counted), and stops only
if an evaluation of the current weights (``CONFIRM_EPISODES`` episodes per seed start state on an ``EvalTask`` pool,
seed = pool seed + iteration, acting by ``--confirm-act``, default ``DEFAULT_ACT``; rollouts always sample from the
unmodified policy) also reaches it; every check is an ``early_stop_check`` event (with its ``act``).  The
evaluation ends early once its failures rule the threshold out (``aborted``, with the partial ``rate``, ``failures``
and ``rate_upper_bound``, the best rate it could still have reached): the decision is the full evaluation's.
A confirmed check also measures the hearts lost per episode (``hearts_lost``, start minus end health, with its SE)
and the bomb value per episode (``bomb_value``: the bomb reward terms, ``BOMB_VALUE``, with its SE): training stops
only once both stopped improving.  With ``--stop-hearts-delta D`` (default 0.02; 0 = no hearts rule) the hearts
lost is not below every earlier confirmed check's by more than max(D, 2 SE); with ``--stop-bombs-delta B``
(default 0.05; 0 = no bombs rule) the bomb value is not above every earlier one's by more than max(B, 2 SE).
Confirmed checks are at least ``--stop-check-gap`` iterations apart (default 50), so the first one never stops
(round 18: a family that reached 99% success after 4 minutes was still losing hearts it went on to stop losing;
round 19, the owner: bomb use keeps improving after success and hearts look done).
Only episodes that started at a room entry count, and the balance is over the seed start states only: episodes of
harvested start states (chain handoffs) are reported as ``harvested/*`` and never move it; ``--curriculum`` episodes
are reported separately as ``curriculum/*``.  ``in_flight/*``, ``success_rate_pessimistic`` and ``started/*``
(``metrics``) show the episodes still running at each rollout's end and the per-start cohort rate.  ``run.json``
and the ``start`` event record the harvested source (``harvested``: dir, state count, fraction, whether resets
draw them; a warning is printed when the dir holds states) and the curriculum tracks loaded with their
trajectory.json times (``curriculum_tracks``).
``--shaping-anneal N`` (outcome fine-tuning, better-play §1a) lowers the pool's shaping scale (``reward.shaping_scale``:
every non-terminal reward and penalty is multiplied by it) linearly to 0 over the first N iterations, then keeps it
at 0, so the policy optimizes the health-scaled terminal outcome (plus ``reward.frame_penalty``, if set).
``--ent-coeff C`` sets the entropy bonus (default 0.01); ``--ent-anneal SHARE`` lowers it linearly to 0 over the last
SHARE of the iterations (§6b).
``--best-of-n RUNS`` (best-of-N self-distillation, §3; ``best_of_n.py``): at the start and every ``--best-every``
iterations the current policy plays RUNS episodes from every seed start state on its own ``EvalTask`` pool
(``--best-parallel`` envs), and its best ``--best-keep`` successful runs per state (success, hearts lost, frames)
become the behavior-cloning batch, weighted ``--best-coeff`` (the demo-regularization term; ``best/*`` metrics).
``--demos FILE... [--demo-coeff C]`` (``demos.py``) fills the same term, for the whole run, with demonstration rows
recorded from a scripted rule (``losses/demo_bc_loss``, ``charts/demo_bc_accuracy``); not with ``--best-of-n``. A row
whose duration is ``demos.ANY_DURATION`` clones its kind and direction only.  A task's own ``demos: {files, coeff}``
(round 40; ``inputs.task_demos``, names under the demos data folder) is cloned the same way: ``--demos`` adds to it,
``--demo-coeff`` overrides its weight, ``--no-task-demos`` leaves it out; the manifest's ``data.demos`` lists every
file cloned with its checksum.
``--sil-coeff C`` (self-imitation learning, §3; ``ppo.SilReplay``): each rollout's rows whose λ=1 return R beat the
critic's value V(s) go into a FIFO replay of ``--sil-capacity`` rows; every minibatch adds
``C · (−log π(a|s) · max(0, R − V) + ½ β · max(0, R − V)²)`` over a minibatch-sized uniform sample of it
(β = ``--sil-value-coeff``; ``losses/sil_*``, ``charts/sil_rows``, ``charts/sil_positive_share``).  0 = off.
``--search JSON`` (Gumbel expert iteration, §2; docs/rust-actor.md "Search"): the pool searches a share of the
training decisions (``EnvPool.rollout(search=JSON)``, e.g. ``'{"candidates":4,"simulations":8,"futures":2,"depth":3,
"fraction":0.25}'``; missing keys take the Rust defaults) and executes the search's choice.  Those rows train the
policy by distillation, ``C · CE(π', π_θ)`` toward the search's improved policy (C = ``--search-coeff``), in place of
the PPO ratio term; value loss, entropy bonus and GAE cover every row (``losses/search_ce``, ``charts/search_rows``,
``charts/search_agreement``).  Searched decisions cost about 100× a plain one.
``--plr`` (prioritized level replay, §5; ``plr.PrioritizedReplay``): after each rollout the seed start states are
scored by their episodes' positive value loss (mean max(GAE advantage, 0)) and the pool draws the next rollout's seed
states by rank-prioritized scores (temperature ``--plr-beta``) mixed with staleness (``--plr-rho``) and uniform
(``--plr-uniform``) sampling instead of its failure-weighted draws (``plr/entropy``, ``plr/top_state``,
``plr/weight/<state>``, ``plr/scored_episodes``).  Curriculum and harvested starts are unaffected.
``--ppg`` (phasic policy gradient, §6a; ``ppo.PPGStore``, ``PPO.auxiliary_phase``): the PPO updates stay as they
are (the policy phase); every ``--ppg-every`` iterations an auxiliary phase trains ``--ppg-aux-epochs`` epochs over
those iterations' rollouts with the value loss ``½(V − R)²`` (R: the GAE returns) plus ``C · KL(π_old ‖ π)`` toward
the policy from before the phase (C = ``--ppg-clone-coeff``; ``ppg/value_loss``, ``ppg/value_loss_start``,
``ppg/kl``, ``ppg/explained_variance``, ``ppg/explained_variance_start``, ``ppg/rows``, ``ppg/seconds`` on the
iterations that run one).
``--curriculum`` starts a share of episodes along trajectories found by ``triforce.explore`` (backward
curriculum, native ``CurriculumSpec``); its shared progress file is ``<run dir>/curriculum.json``.
``--checkpoint-every N`` (round 25) also keeps the checkpoint of every Nth iteration of this run as
``<run dir>/checkpoints/it<iteration:06d>/`` (``registry.snapshot_checkpoint``: ``ckpt.pt`` as saved then, with its
``version`` and ``act``), for choosing a checkpoint by the chain (``triforce select-checkpoint``);
``--checkpoint-keep K`` keeps only the newest K.  Without it nothing differs.

Live progress goes to an event stream (``events.py``): ``--events FILE`` appends to a caller-owned stream
(``scripts/train_round.py``); otherwise the run gets its own ``logs/<yymmdd>_<NNN>_<specialist>/`` folder with
``training.json`` and ``<specialist>.jsonl``, ending with an ``end`` event.

Weights come from ``--load`` or else the specialist's ``warm_start``: a checkpoint file, a run dir, or a specialist
name (its promoted checkpoint; ``--load <own name>`` continues the promoted model).  Loading a checkpoint of the
same specialist also restores the optimizer state and the iteration/step counters; a different specialist's
checkpoint only supplies weights.  With ``obs.target`` on, a checkpoint from before the ``target`` block (schema 1)
is widened to the current layout (``model.widen_policy``: the new inputs start at zero, so it acts exactly as
before) and its optimizer state is dropped; with it off the checkpoint keeps its own layout.
"""

import argparse
import json
import math
import os
import shutil
import signal
import sys
import time
import traceback
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Dict, Iterable, Optional

import torch

from . import gpu, lineage, manifest, paths, registry, store
from ._native import CurriculumSpec, EnvPool, TrainTask
from .best_of_n import collect_best, success_by_state
from .clips import OFF_LABEL, episode_jobs
from .demos import load_demos, recipe as demo_recipe, row_weights
from .events import (LOGS_DIR_ENV, PROGRESS_METRICS, EventLog, TrainingPlan, has_plan, new_log_dir,
                     write_json_atomic)
from .jobs import Speed, announce, flag, work
from .jobspeed import network_name
from .jobs import progress as job_progress
from .metrics import MetricsLogger, format_summary
from .model import ModelConfig, ZeldaPolicy, obs_spec_from_space
from .observation import observation_space
from .inputs import MissingInput, check_route_tables, check_task, task_demos, watch_note
from .ppo import PPO, IterationResult, PPOConfig, check_discount
from .run_stats import TRAIN_NAME as TRAIN_STATS
from .run_stats import write_train as write_train_stats
from .specialist import SpecialistConfig, list_specialists, load_specialist


# Episodes per seed start state of the evaluation that confirms an early-stop proposal (``EarlyStop``).
CONFIRM_EPISODES = 50

# The bomb reward terms per count (crates/env/src/critic.rs critique_item_usage and EQUIPMENT; ``info['bombs']``):
# an episode's bomb value is what its bombs earned in rewards.
BOMB_VALUE = {'hits': 0.5, 'armed': 0.75, 'picked_up': 0.5, 'placed': -0.25}


def bomb_value(bombs: dict) -> float:
    """An episode's bomb value from its ``bombs`` counts (``BOMB_VALUE``)."""
    return sum(weight * bombs.get(stat, 0) for stat, weight in BOMB_VALUE.items())


class EarlyStop:
    """Proposes an early stop once the start-state-balanced success rate of the per-start cohorts >= threshold for
    `patience` consecutive iterations; ``train`` confirms each proposal with an evaluation (``confirm_stop``).

    Fed with the released cohorts (``metrics.EpisodeTracker``: the room-entry episodes that started in one rollout,
    released once all of them ended), so a slow failure counts with the rollout it started in instead of arriving
    late.  The start-state pool oversamples states that fail, so the raw ``success_rate`` mostly measures the hardest
    (or an unwinnable) state and moves with the sampling as well as the policy.  Balanced = mean over start states of
    each state's exact success rate over its most recent whole cohorts that together cover at least ``window``
    episodes (a cohort with 113 episodes of a state counts all 113); every state seen needs ``min_episodes`` first.
    A start state played with the run-time clips switch off is a state of its own (``<state>:clips-off``,
    ``clips.label``; round 22), so a clip family's balanced rate weighs both switch states like rooms: neither
    can carry the stop while the other fails (``balanced_by_switch`` keeps the mean of each, ``clips_balanced/*``).
    ``seed_states`` (the pool's seed labels, ``EnvPool.start_states``; None = every label, e.g. one pinned
    ``--start-state``) are the states balanced over: other room-entry episodes (harvested chain handoffs, one label
    per file) never move the rate; ``harvested`` holds their (successes, episodes) of the last update, logged as
    ``harvested/success_rate``.

    Guards: no proposal before ``min_iterations`` updates (``ceil(max_steps / steps per env) + patience``: a budget
    failure could not have been counted earlier); an iteration that finished no room-entry episode, or whose share
    of envs with an episode older than half the step budget exceeds ``1 - threshold``, resets the streak.
    """

    def __init__(self, threshold: Optional[float], patience: int, window: int = 20, min_episodes: int = 5,
                 min_iterations: int = 0, seed_states: Optional[Iterable[str]] = None):
        # pylint: disable=too-many-arguments, too-many-positional-arguments
        self.threshold = threshold
        self.patience = patience
        self.min_episodes = min_episodes
        self.window = window
        self.min_iterations = min_iterations
        self.seed_states = None if seed_states is None else frozenset(seed_states)
        self.results: Dict[str, Deque[tuple[int, int]]] = {}     # state -> per-cohort (successes, episodes)
        self.harvested = (0, 0)
        self.balanced: Optional[float] = None
        self.balanced_by_switch: dict[str, float] = {}
        self.streak = 0
        self.iterations = 0

    def state_rate(self, state: str) -> tuple[int, int]:
        """(successes, episodes) of ``state`` over its covered cohorts."""
        history = self.results[state]
        return sum(s for s, _ in history), sum(e for _, e in history)

    def rates(self) -> dict[str, float]:
        """Each state's success rate over its covered cohorts."""
        return {state: s / e for state, (s, e) in ((state, self.state_rate(state)) for state in self.results) if e}

    def add(self, cohort: Counter):
        """One cohort's (start state, success) -> episodes counts; states outside ``seed_states`` add to
        ``harvested`` instead."""
        counts: Dict[str, list[int]] = {}
        for (state, success), count in cohort.items():
            base = state[:-len(OFF_LABEL)] if state is not None and state.endswith(OFF_LABEL) else state
            if self.seed_states is not None and base not in self.seed_states:
                self.harvested = (self.harvested[0] + (count if success else 0), self.harvested[1] + count)
                continue
            entry = counts.setdefault(state, [0, 0])
            entry[0] += count if success else 0
            entry[1] += count
        for state, (successes, episodes) in counts.items():
            history = self.results.setdefault(state, deque())
            history.append((successes, episodes))
            total = sum(e for _, e in history)
            while total - history[0][1] >= self.window:     # the older cohorts aren't needed for the window
                total -= history.popleft()[1]

    def update(self, cohorts, finished: int, over_half_budget: Optional[float] = None) -> bool:
        """One training iteration: its released ``cohorts`` (Counters, in rollout order), the room-entry episodes
        it finished and its ``in_flight/over_half_budget``; True = propose a stop."""
        self.iterations += 1
        self.harvested = (0, 0)
        for cohort in cohorts:
            self.add(cohort)
        rates = [self.state_rate(state) for state in self.results]
        if not rates or any(episodes < self.min_episodes for _, episodes in rates):
            self.balanced = None
            self.balanced_by_switch = {}
        else:
            self.balanced = sum(successes / episodes for successes, episodes in rates) / len(rates)
            by_switch: dict[str, list[float]] = {}
            for state in self.results:
                successes, episodes = self.state_rate(state)
                switch = 'off' if str(state).endswith(OFF_LABEL) else 'on'
                by_switch.setdefault(switch, []).append(successes / episodes)
            self.balanced_by_switch = {name: sum(values) / len(values) for name, values in by_switch.items()}
        if self.threshold is None:
            return False
        blind = finished == 0 or (over_half_budget is not None and over_half_budget > 1 - self.threshold)
        if blind or self.balanced is None or self.balanced < self.threshold:
            self.streak = 0
        else:
            self.streak += 1
        return self.streak >= self.patience and self.iterations >= self.min_iterations

    def reset(self):
        """A proposal the confirmation evaluation turned down: the streak starts over."""
        self.streak = 0


def _search_settings(text: str) -> dict:
    """``--search``: a JSON object of ``EnvPool.rollout`` search settings (the pool validates the keys)."""
    try:
        settings = json.loads(text)
    except json.JSONDecodeError as err:
        raise argparse.ArgumentTypeError(f"not JSON: {err}") from err
    if not isinstance(settings, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return settings


def parse_args(argv=None):
    """Command line."""
    parser = argparse.ArgumentParser(prog='python -m triforce.train', description=__doc__.split('\n\n')[0])
    parser.add_argument('--specialist', required=True, help="specialists/<name>.yaml")
    parser.add_argument('--load', default=None,
                        help="checkpoint file, run dir, a specialist name (its promoted checkpoint), a team slot "
                             "(family@route, family@route:late) or a store run (FAMILY/RUN) to start from")
    parser.add_argument('--parallel', type=int, default=1, help="number of envs in the pool")
    parser.add_argument('--threads', type=int, default=None,
                        help="env worker threads (default: min(parallel, cpu count))")
    parser.add_argument('--iterations', type=int, default=100, help="PPO iterations (rollout + update)")
    parser.add_argument('--steps-per-update', type=int, default=PPOConfig.target_steps)
    parser.add_argument('--device', default='cuda', choices=['cpu', 'cuda'],
                        help="where the PPO update runs (default cuda; without a GPU this is an error: training on "
                             "the CPU is opt-in, --device cpu)")
    parser.add_argument('--run-id', default=None)
    parser.add_argument('--models-dir', default=None,
                        help=f"an old-style models folder to read and write (default ${registry.MODELS_DIR_ENV}, else "
                             "<repo>/models while it exists, else the shared store: the run is allocated there and "
                             "sealed at the end)")
    parser.add_argument('--team', default=None,
                        help="the store's team --load names resolve in (NAME, current, NAME+SLOT=RUN...; default "
                             "the current one); the run is allocated in the store and sealed at the end")
    parser.add_argument('--data', action='append', default=[], metavar='KIND=NAME',
                        help="read this store snapshot of a data kind (harvested, trajectories); default: this "
                             "checkout's own folder while it has one, else the kind's current snapshot")
    parser.add_argument('--resume', default=None, metavar='FAMILY/RUN',
                        help="continue an open store run of yours (a training that was interrupted) in place")
    parser.add_argument('--save-every', type=int, default=10, help="checkpoint every N iterations (and at the end)")
    parser.add_argument('--checkpoint-every', type=int, default=0, metavar='N',
                        help="also keep a numbered checkpoint every N iterations of this run in <run>/checkpoints/"
                             "it<iteration>/ (each loadable like ckpt.pt; registry.snapshot_checkpoint; 0 = none, "
                             "the default)")
    parser.add_argument('--checkpoint-keep', type=int, default=0, metavar='K',
                        help="keep only the newest K numbered checkpoints (0 = all)")
    parser.add_argument('--learning-rate', type=float, default=PPOConfig.learning_rate)
    parser.add_argument('--ent-coeff', type=float, default=PPOConfig.ent_coeff,
                        help="entropy bonus weight (default %(default)s)")
    parser.add_argument('--ent-anneal', type=float, default=PPOConfig.ent_anneal,
                        help="share of the iterations, at the end, over which the entropy bonus falls to 0")
    parser.add_argument('--shaping-anneal', type=int, default=PPOConfig.shaping_anneal,
                        help="iterations over which the shaping scale falls linearly to 0 (outcome fine-tuning)")
    parser.add_argument('--start-state', default=None, help="pin every episode to this savestate (name or path)")
    parser.add_argument('--states-dir', default=None,
                        help="where bare start-state names resolve (default: $TRIFORCE_STATES_DIR or triforce/states)")
    parser.add_argument('--best-of-n', type=int, default=0, metavar='RUNS',
                        help="best-of-N self-distillation (better-play §3): every --best-every iterations, play RUNS "
                             "episodes from every seed start state and behavior-clone the best --best-keep "
                             "successful runs of each state (weight --best-coeff); 0 = off")
    parser.add_argument('--best-keep', type=int, default=2)
    parser.add_argument('--best-every', type=int, default=20)
    parser.add_argument('--best-coeff', type=float, default=0.2)
    parser.add_argument('--best-parallel', type=int, default=4, help="envs of the best-of-N collection pool")
    parser.add_argument('--demos', nargs='+', default=None, metavar='FILE',
                        help="demonstration files (triforce.demos, .npz) to behavior-clone during PPO (weight "
                             "--demo-coeff); not with --best-of-n, which fills the same term")
    parser.add_argument('--demo-coeff', type=float, default=None,
                        help="weight of the demonstrations' cloning loss (default: the task's demos: coeff, else "
                             "0.2)")
    parser.add_argument('--no-task-demos', action='store_true',
                        help="leave out the demonstration files the task declares (demos:)")
    parser.add_argument('--sil-coeff', type=float, default=PPOConfig.sil_coeff,
                        help="self-imitation learning (better-play §3): weight of the SIL loss on replayed rows whose "
                             "Monte-Carlo return beat the critic; 0 = off")
    parser.add_argument('--sil-value-coeff', type=float, default=PPOConfig.sil_value_coeff,
                        help="SIL value-term weight (beta)")
    parser.add_argument('--sil-capacity', type=int, default=PPOConfig.sil_capacity, help="SIL replay rows (FIFO)")
    parser.add_argument('--search', type=_search_settings, default=None, metavar='JSON',
                        help="Gumbel expert iteration (better-play §2): EnvPool.rollout search settings as a JSON "
                             "object, e.g. '{\"candidates\":4,\"simulations\":8,\"futures\":2,\"depth\":3,"
                             "\"fraction\":0.25}'; searched rows train by distillation toward the search's policy")
    parser.add_argument('--search-coeff', type=float, default=PPOConfig.search_coeff,
                        help="weight of the search distillation loss CE(pi', pi)")
    parser.add_argument('--plr', action='store_true',
                        help="prioritized level replay (better-play §5): draw seed start states by their recent "
                             "positive value loss (rank-prioritized, plus staleness and uniform shares)")
    parser.add_argument('--plr-beta', type=float, default=PPOConfig.plr_beta, help="PLR rank temperature")
    parser.add_argument('--plr-rho', type=float, default=PPOConfig.plr_rho, help="PLR staleness share")
    parser.add_argument('--plr-uniform', type=float, default=PPOConfig.plr_uniform, help="PLR uniform share")
    parser.add_argument('--ppg', action='store_true',
                        help="phasic policy gradient (better-play §6a): every --ppg-every iterations, an auxiliary "
                             "phase of value training with a KL clone term toward the policy from before it")
    parser.add_argument('--ppg-every', type=int, default=PPOConfig.ppg_every,
                        help="policy-phase iterations per auxiliary phase")
    parser.add_argument('--ppg-aux-epochs', type=int, default=PPOConfig.ppg_aux_epochs,
                        help="epochs of each auxiliary phase")
    parser.add_argument('--ppg-clone-coeff', type=float, default=PPOConfig.ppg_clone_coeff,
                        help="weight of KL(pi_old || pi) in the auxiliary phase")
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--stop-success', type=float, default=None,
                        help="stop early once the start-state-balanced training success (balanced_success_rate, "
                             "see EarlyStop) >= this for --stop-patience iterations")
    parser.add_argument('--stop-patience', type=int, default=5)
    parser.add_argument('--stop-hearts-delta', type=float, default=0.02,
                        help="a stop also needs the hearts lost per episode to have stopped improving: a confirmed "
                             "check whose mean hearts lost (start - end, confirmation evaluation) is more than "
                             "max(this, 2 SE) below every earlier confirmed check's trains on; 0: no hearts rule")
    parser.add_argument('--stop-bombs-delta', type=float, default=0.05,
                        help="a stop also needs the bomb value per episode (the bomb reward terms in the "
                             "confirmation evaluation) to have stopped improving: a confirmed check whose mean is more "
                             "than max(this, 2 SE) above every earlier confirmed check's trains on; 0: no bombs rule")
    parser.add_argument('--stop-check-gap', type=int, default=50,
                        help="iterations between two confirmed checks (of the hearts lost and the bomb value)")
    parser.add_argument('--confirm-act', type=registry.act_argument(allow_model=False), default=registry.DEFAULT_ACT,
                        help=f"how the early-stop confirmation evaluation acts ({registry.ACT_HELP}; default "
                             f"{registry.DEFAULT_ACT}); the rollouts always sample from the unmodified policy")
    parser.add_argument('--curriculum', default=None,
                        help="trajectories dir from triforce.explore: backward-curriculum starts "
                             "(crates/env/src/curriculum.rs); default: the specialist's curriculum config")
    parser.add_argument('--no-curriculum', action='store_true', help="ignore the specialist's curriculum config")
    parser.add_argument('--curriculum-fraction', type=float, default=None,
                        help="share of resets that start on a trajectory while any is incomplete (default: config)")
    parser.add_argument('--curriculum-threshold', type=float, default=None, help="default: config")
    parser.add_argument('--curriculum-unrecorded', choices=('resume', 'fresh'), default=None,
                        help="a --load continuation of a run whose run.json does not record the trajectories of its "
                             "curriculum progress: resume that progress, or start fresh (required then)")
    parser.add_argument('--same-recipe-as', default=None, metavar='RUN',
                        help="refuse to start unless this training's manifest (triforce.manifest) is RUN's (a run "
                             "dir, run.json, chain output or stats file) but for the run's own fields (seed, run id, "
                             "outputs) and --except; every difference is printed")
    parser.add_argument('--except', dest='except_', type=lambda text: [k for k in text.split(',') if k],
                        default=[], metavar='KEY,...',
                        help="with --same-recipe-as: the keys this arm changes (a key names every manifest path "
                             "whose dotted parts it matches: sil_coeff, harvested, reward.firing_lines)")
    parser.add_argument('--events', default=None,
                        help="append events to this JSONL; in a folder with a training.json its caller (train_round) "
                             "owns the stream and writes its final 'end', else this run writes a plan beside it; "
                             "default: a new folder under --logs-dir with training.json and <specialist>.jsonl")
    parser.add_argument('--logs-dir', default=None, help=f"default ${LOGS_DIR_ENV} or <repo>/logs")
    return parser.parse_args(argv)


_HELD = {'depth': 0, 'signum': None}       # ``interrupts_held``: how deep, and a SIGTERM that came meanwhile


def interrupt_on_sigterm():
    """Makes SIGTERM raise KeyboardInterrupt, so a killed run still saves its checkpoint and writes its final
    events.  (Background processes can inherit an ignored SIGINT; SIGTERM always arrives.)  Inside
    ``interrupts_held`` the signal is kept and raised as the block ends."""
    def handler(signum, frame):  # pylint: disable=unused-argument
        if _HELD['depth']:
            _HELD['signum'] = signum
            return
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, handler)


@contextmanager
def interrupts_held():
    """A block a SIGTERM must not cut (``interrupt_on_sigterm``): the KeyboardInterrupt comes as it ends.  An
    exception raised in library code that waits on a ``threading.Condition`` is not always a KeyboardInterrupt: when
    TensorBoard's bounded queue was still filled from the training's own thread (``MetricsLogger`` has one for it
    now), the interrupt raised while ``queue.put`` waited for room could surface as ``RuntimeError: release unlocked
    lock`` (``Condition.wait`` re-acquires its lock in a Python ``finally``), which no ``except KeyboardInterrupt``
    catches: the training ended in a traceback, exit 1, without its summary (Gen40fix:
    ``test_an_interrupted_run_saves_but_exits_130`` under load)."""
    _HELD['depth'] += 1
    try:
        yield
    finally:
        _HELD['depth'] -= 1
    if not _HELD['depth'] and _HELD['signum'] is not None:
        signum, _HELD['signum'] = _HELD['signum'], None
        raise KeyboardInterrupt(f"signal {signum}")


EXIT_INTERRUPTED = 130


def run_status(run_dir) -> Optional[str]:
    """``train_summary.json``'s status (completed | early_stop | interrupted), or None without a summary (a run that
    crashed, is still running, or predates the field)."""
    path = Path(run_dir) / 'train_summary.json'
    if not path.is_file():
        return None
    with open(path, encoding='utf-8') as file:
        return json.load(file).get('status')


def cli(argv=None) -> int:
    """``python -m triforce.train`` / ``triforce train`` (a job: ``triforce job run -- ...``, ``jobs.announce``):
    trains, then exits 0, or ``EXIT_INTERRUPTED`` if the run was interrupted (its checkpoint and summary are still
    saved) or stopped before training started, ``gpu.OVER_BUDGET_CODE`` when it needed more graphics memory than its
    job asked for."""
    interrupt_on_sigterm()
    try:
        run_dir = main(argv)
    except KeyboardInterrupt:
        print("[train] stopped before training started", flush=True)
        return EXIT_INTERRUPTED
    except (MissingInput, RecipeMismatch) as error:
        print(f"triforce train: error: {error}", file=sys.stderr, flush=True)
        return 2
    except Exception as error:
        over = gpu.over_budget(error)
        if over is None:
            raise
        print(f"[train] graphics memory: {over}", file=sys.stderr, flush=True)
        return gpu.OVER_BUDGET_CODE
    return EXIT_INTERRUPTED if run_status(run_dir) == 'interrupted' else 0


def resolve_warm_start(value: str, root) -> Path:
    """A warm_start entry (``--load``, the yaml's ``warm_start``): a checkpoint file, a run dir holding one, a team
    slot (``family@route``: its ``promoted.<route>``, ``family@route:late``: its ``late.<route>``,
    ``family@route[ROOM]``: its ``room.<route>.<room>``), a store run (``FAMILY/RUN``), or a family name (its promoted
    checkpoint).  Anything else raises ``MissingInput`` naming what was looked for (round 40: a mistyped run dir was
    read as a family name)."""
    path = Path(value)
    if path.is_file():
        return path
    if path.is_dir():
        if (path / registry.CHECKPOINT_NAME).is_file():
            return path
        raise MissingInput(f"warm start {value}: a directory without {registry.CHECKPOINT_NAME}")
    if '@' in value:
        family, route, late = store.split_slot(value)
        room = store.slot_room(value)
        pointer = (registry.room_pointer(family, root, route, room) if room is not None else
                   registry.late_pointer(family, root, route) if late else
                   registry.promoted_pointer(family, root, route))
        if not pointer.is_file():
            raise MissingInput(f"warm start {value}: no {pointer.name} for {family} in {registry.models_root(root)}")
        return store.out_of_view(registry.run_dir(family, pointer.read_text(encoding='utf-8').strip(), root) /
                                 registry.CHECKPOINT_NAME)
    if '/' in value and not value.endswith('.pt') and paths.store_exists():
        try:
            return Path(store.get_run(store.parse_run(value))['path']) / registry.CHECKPOINT_NAME
        except paths.MissingError as error:
            raise MissingInput(f"warm start {value}: {error}") from None
    if os.sep in value or value.endswith('.pt') or value not in list_specialists():
        raise MissingInput(f"warm start {value}: no checkpoint file or run dir there, and no family of that name")
    try:
        return store.out_of_view(registry.promoted_checkpoint(value, root))
    except FileNotFoundError as error:
        raise MissingInput(f"warm start {value}: {error}") from None


def initial_model(args, config: SpecialistConfig, root):
    """(network, optimizer_state, start_iteration, start_steps, source, parent): ``parent`` the loaded checkpoint's
    identity (``lineage.identity``: family, run, iterations, SHA-1), None from scratch."""
    if args.load:
        source = str(resolve_warm_start(args.load, root))
    else:
        source = str(resolve_warm_start(config.warm_start, root)) if config.warm_start else None
    if registry.wand_on(config):
        raise SystemExit(f"{config.name} offers the magic wand (items: {{wand: true}}): a 100% network trains in the lab "
                         "(python -m triforce.lab.train, a hitnet with the 'wand' token group)")
    if source is None:
        network = ZeldaPolicy(observation_space(), ModelConfig())
        return network, None, 0, 0, None, None

    # obs.target wants the full layout: an older checkpoint without `target` is widened (zero-initialised inputs).
    wanted = obs_spec_from_space(observation_space()) if config.obs.target else None
    network, checkpoint = registry.load_model(source, obs_spec=wanted)
    registry.check_forms(checkpoint, source, [config])
    parent = lineage.identity(checkpoint, source)
    added = sorted(set(network.config.obs_spec) - set(checkpoint['model_config']['obs_spec']))
    if added:
        print(f"[train] widened {source} to the current observation layout ({added} start at zero, fresh optimizer)")
    if args.load and checkpoint['specialist'] == config.name:
        optimizer = None if added else checkpoint.get('optimizer')
        return network, optimizer, checkpoint['iterations'], checkpoint['steps'], source, parent
    return network, None, 0, 0, source, parent


# Arguments that change nothing in the graphics memory a training takes.
WEIGHTLESS_ARGS = ('run_id', 'resume', 'seed', 'iterations', 'learning_rate', 'ent_coeff', 'events', 'logs_dir', 'load',
                   'save_every', 'same_recipe_as', 'except_', 'start_state', 'states_dir', 'models_dir')


def card_setup(args) -> Optional[dict]:
    """What the graphics memory of this training is on record by (``gpu.setup``)."""
    if args.device != 'cuda':
        return None
    return gpu.setup(f"training, {args.specialist}, {args.parallel} games",
                     {key: value for key, value in vars(args).items() if key not in WEIGHTLESS_ARGS},
                     (*gpu.TRAIN_CODE, 'plr.py', 'train.py'))


def steps_per_iteration(args) -> int:
    """Env steps one iteration trains: ``--steps-per-update`` rounded down to a multiple of ``--parallel`` (each env
    steps ``steps_per_update // parallel`` decisions)."""
    return (args.steps_per_update // args.parallel) * args.parallel


def validate_args(args):
    """Rejects values that would crash mid-run or train something other than what is reported (SystemExit)."""
    checks = [(args.parallel >= 1, "--parallel must be >= 1"),
              (args.iterations >= 1, "--iterations must be >= 1"),
              (args.save_every >= 1, "--save-every must be >= 1"),
              (args.stop_patience >= 1, "--stop-patience must be >= 1"),
              (args.stop_hearts_delta >= 0, "--stop-hearts-delta must be >= 0"),
              (args.stop_bombs_delta >= 0, "--stop-bombs-delta must be >= 0"),
              (args.stop_check_gap >= 1, "--stop-check-gap must be >= 1"),
              (args.best_of_n <= 0 or args.best_every >= 1, "--best-every must be >= 1"),
              (not (args.demos and args.best_of_n > 0), "--demos and --best-of-n both fill the cloning term"),
              (args.demo_coeff is None or args.demo_coeff >= 0, "--demo-coeff must be >= 0"),
              (args.steps_per_update >= args.parallel, "--steps-per-update must be >= --parallel"),
              (args.device != 'cuda' or torch.cuda.is_available(),
               "--device cuda (the default) needs a GPU, and none is available: pass --device cpu to train on the CPU")]
    for ok, message in checks:
        if not ok:
            raise SystemExit(message)


def open_events(args, specialist: str, run_id: str, run_dir: Path, argv: list[str]):
    """(EventLog, TrainingPlan or None).  ``--events FILE`` in a folder with a plan: the caller (train_round) owns
    the plan, the stream and its final 'end'.  Otherwise this training run writes a plan, in FILE's folder or a log
    folder of its own (``--logs-dir``), and the final 'end' event itself."""
    context = {'specialist': specialist, 'run_id': run_id}
    if args.events and has_plan(args.events):
        return EventLog(args.events, **context), None
    stream = Path(args.events) if args.events else new_log_dir(specialist, args.logs_dir) / f'{specialist}.jsonl'
    plan = TrainingPlan(stream.parent, specialist, 'train', [{
        'specialist': specialist, 'run_id': run_id, 'events': stream.name, 'run_dir': str(run_dir),
        'target_iterations': args.iterations, 'target_steps': args.iterations * steps_per_iteration(args)}],
                        command=['python', '-m', 'triforce.train', *argv],
                        work=work(train_steps=args.iterations * steps_per_iteration(args)))
    plan.update_run(0, status='running')
    print(f"[train] events: {stream}")
    return EventLog(stream, **context), plan


def continued_run_dir(args, source: Optional[str], start_iteration: int) -> Optional[Path]:
    """The run dir a ``--load`` continuation (same specialist: counters and optimizer restored) comes from."""
    if not args.load or source is None or start_iteration == 0:
        return None
    path = Path(source)
    return (path if path.is_dir() else path.parent).resolve()


def _recorded_trajectories(run_dir: Path) -> tuple[bool, Optional[str]]:
    """(recorded, trajectories) of the curriculum ``run_dir`` trained on: its ``run.json`` ``curriculum`` (None: no
    curriculum); (False, None) for a run whose ``run.json`` is missing or predates that field."""
    try:
        record = json.loads((run_dir / 'run.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False, None
    return ('curriculum' in record), record.get('curriculum')


def curriculum_dir(args, config, trajectories_root: Optional[Path] = None) -> Optional[str]:
    """The run's curriculum folder: ``--curriculum``, else the task's ``curriculum.trajectories``, else
    ``<trajectories_root>/<family>`` (``Where``: this checkout's ``trajectories/`` or a store snapshot; default
    ``paths.data_dir('trajectories')``, the same rule), when the task enables it or ``--curriculum`` is given (and not
    ``--no-curriculum``); None without a curriculum."""
    settings = config.curriculum
    if args.no_curriculum or not (args.curriculum or settings.enabled):
        return None
    return str(args.curriculum or settings.trajectories
               or (trajectories_root or paths.data_dir('trajectories')) / config.name)


def curriculum_spec(args, config, out_dir: Path, continued: Optional[Path] = None,
                    trajectories_root: Optional[Path] = None) -> tuple[Optional[CurriculumSpec], Optional[str]]:
    """(spec, trajectories dir) of the run's curriculum (``curriculum_dir``; ``trajectories_root``: ``Where``'s
    trajectories, this checkout's or a store snapshot).  Progress (``<run dir>/curriculum.json``) starts fresh, except
    for a ``--load`` continuation (``continued``: its run dir) on the same trajectories, which resumes the loaded run's
    progress (copied; tracks whose length changed or that are new start fresh, ``Curriculum::new``).  A loaded run
    whose ``run.json`` does not record its trajectories needs ``--curriculum-unrecorded resume|fresh``
    (``MissingInput`` without it; round 40: such runs counted as the same).  The task's two T4 switches (2.0.4.0,
    off unless set: ``curriculum.stuck`` and ``curriculum.phase_starts``, ``env::curriculum``) are passed as they are."""
    trajectories = curriculum_dir(args, config, trajectories_root)
    if trajectories is None:
        return None, None
    settings = config.curriculum
    state_path = out_dir / 'curriculum.json'
    resume = continued / 'curriculum.json' if continued is not None else None
    same = False
    if resume is not None and resume.is_file():
        recorded, recorded_dir = _recorded_trajectories(continued)
        if recorded:
            same = recorded_dir is not None and Path(recorded_dir).resolve() == Path(trajectories).resolve()
        elif args.curriculum_unrecorded is None:
            raise MissingInput(f"--load {continued}: its run.json does not record the trajectories of its curriculum "
                               f"progress {resume}; pass --curriculum-unrecorded resume (keep that progress on "
                               f"{trajectories}) or --curriculum-unrecorded fresh")
        else:
            same = args.curriculum_unrecorded == 'resume'
    if same:
        if resume.resolve() != state_path.resolve():
            shutil.copyfile(resume, state_path)
        print(f"[train] curriculum resumes {resume}")
    else:
        state_path.unlink(missing_ok=True)
    fraction = settings.fraction if args.curriculum_fraction is None else args.curriculum_fraction
    threshold = settings.threshold if args.curriculum_threshold is None else args.curriculum_threshold
    block = config.to_dict()['curriculum']
    stuck = block.get('stuck')
    return CurriculumSpec(trajectories, str(state_path), fraction=fraction, threshold=threshold,
                          stuck=(stuck['episodes'], stuck['success']) if stuck else None,
                          phase_fraction=block.get('phase_starts') or 0.0,
                          phase_kinds=block.get('phase_kinds') or []), trajectories


# The options of the store: left out of run.json's ``args`` when unset, so a run of the layout before the store
# records what it recorded before.
STORE_ARGS = ('team', 'data', 'resume')


@dataclass
class Where:
    """Where a training reads and writes: ``models`` (networks ``--load`` names resolve in), ``root`` (the folder its
    run dir is ``<root>/<family>/<run>`` of: the models folder, or the store's ``runs/``), ``run`` (its store run,
    None outside the store), ``team`` (the effective store team, recorded), ``data`` (kind -> (folder, record)
    of the data snapshots it reads; a missing kind is (None, None))."""
    models: Path
    root: Path
    run: Optional['store.Run'] = None
    team: Optional[dict] = None
    data: dict = field(default_factory=dict)

    def folder(self, kind: str) -> Optional[Path]:
        return self.data.get(kind, (None, None))[0]

    def snapshot(self, kind: str) -> Optional[Path]:
        """The kind's folder when it is a store snapshot (not this checkout's own folder)."""
        path, record = self.data.get(kind, (None, None))
        return path if record is not None and 'snapshot' in record else None

    def records(self) -> list:
        return [record for _, record in self.data.values() if record is not None]


def data_sources(args, config) -> dict:
    """kind -> (folder, record) of the harvested states and trajectories a training of task ``config`` reads
    (``paths.data_source``: the task's ``harvested_snapshot`` or ``--data KIND=NAME``, else this checkout's own folder
    while it has one, else the kind's current snapshot); a kind that is nowhere is (None, None) and the training
    behaves as it always did without it (a named one is an error). ``--data harvested=X`` with a task naming another
    snapshot is refused."""
    names = {}
    for item in args.data:
        kind, sep, name = item.partition('=')
        if not sep or kind not in ('harvested', 'trajectories') or not name:
            raise SystemExit(f"--data {item}: KIND=NAME with KIND harvested or trajectories")
        names[kind] = name
    task = config.harvested_snapshot
    if task is not None and names.get('harvested', task) != task:
        raise SystemExit(f"triforce train: --data harvested={names['harvested']}: {config.name} names "
                         f"harvested_snapshot {task!r}")
    found = {}
    for kind in ('harvested', 'trajectories'):
        name = task if kind == 'harvested' and task is not None else names.get(kind)
        try:
            found[kind] = paths.data_source(kind, name)
        except paths.MissingError as error:
            if kind in names:
                raise SystemExit(f"triforce train: --data {kind}={names[kind]}: {error}") from error
            if name is not None:
                raise SystemExit(f"triforce train: {config.name} names harvested_snapshot {name!r}: {error}") \
                    from error
            found[kind] = (None, None)
    return found


def source_lines(args, data: dict, config) -> dict:
    """kind -> one line saying which data the training of task ``config`` reads and why (printed at its start,
    carried by its manifest): this checkout's own folder (the layout before the store), a store snapshot (the task's
    ``harvested_snapshot``, ``--data``, the checkout's pin in ``triforce/data_pins.yaml``, or the kind's current one),
    or none."""
    named = {item.partition('=')[0] for item in args.data}
    lines = {}
    for kind, (path, record) in data.items():
        if record is None:
            lines[kind] = (f"none: this checkout has no {paths.legacy_data(kind)} and the store has no current "
                           f"{kind} snapshot")
        elif record.get('legacy'):
            lines[kind] = f"this checkout's folder {path} (the layout before the store)"
        else:
            why = ("named by the task's harvested_snapshot" if kind == 'harvested' and config.harvested_snapshot
                   else '--data' if kind in named else f'pinned by {paths.PINS_FILE}' if record.get('pinned')
                   else 'current')
            lines[kind] = f"store snapshot {record['snapshot']} ({why}: {path})"
    return lines


def where_to(args, config) -> Where:
    """The training's ``Where``: in the store when a store team plays (``--team``, or no models folder here and the
    store has a current one) or ``--resume`` names an open run: its run allocated there (``--run-id`` its name;
    ``--load`` of a store run its parent) or resumed; else the models folder as before."""
    specialist = config.name
    models = registry.models_root(args.models_dir)
    team = registry.team_in_use(args.models_dir)
    data = data_sources(args, config)
    if team is None and args.resume is None:
        return Where(models, models, data=data)
    if args.resume is not None:
        run = store.resume_run(store.parse_run(args.resume, specialist))
        if run.family != specialist:
            raise SystemExit(f"--resume {args.resume}: a run of {run.family}, not {specialist}")
        args.load = str(run.path)
        return Where(models, paths.runs_dir(), run, team, data)
    parent = None
    if args.load:
        try:
            parent = store.run_of_path(resolve_warm_start(args.load, models))
        except (FileNotFoundError, store.StoreError):
            parent = None
    run = store.allocate_run(specialist, args.run_id, parent=parent, origin='train', team=team,
                             data=[record for _, record in data.values() if record is not None])
    print(f"[train] store run {run.identity} (open until the training ends; {run.path})", flush=True)
    return Where(models, paths.runs_dir(), run, team, data)


def main(argv=None) -> Path:
    """Runs training; returns the run directory.  In the store (``where_to``) the run is sealed when the training
    ends (completed or stopped early); an interrupted or failed one stays open, and its owner continues it with
    ``--resume FAMILY/RUN``."""
    argv = sys.argv[1:] if argv is None else list(argv)
    from .nets.serve import learner_process  # pylint: disable=import-outside-toplevel
    learner_process()           # its learner uses the GPU beside the rollouts' server: no CUDA graphs there
    gpu.hold()                  # the job's graphics memory (``triforce job run --vram``), before anything is there
    args = parse_args(argv)
    validate_args(args)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    if args.threads is None:
        args.threads = min(args.parallel, os.cpu_count() or 1)
    if args.threads < 1:
        raise SystemExit("--threads must be >= 1")
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    registry.use_team(args.team, args.models_dir)

    # The data snapshots the run reads (``data_sources``: the task's named snapshot, this checkout's folders, else the
    # store's), so the checks below look where the training will.
    task = load_specialist(args.specialist)
    probe = Where(Path(), Path(), data=data_sources(args, task))
    sources = source_lines(args, probe.data, task)
    for kind, line in sources.items():
        print(f"{kind}: {line}", file=sys.stderr, flush=True)
    config = with_data(task, probe)
    specialist = config.name
    # Every input the task declares is checked before the job waits its turn (round 40: missing is an error, never
    # "none"); a pinned --start-state draws none of them, but a route without its arrival table trains from no start.
    warm_start = args.load or config.warm_start
    source = resolve_warm_start(warm_start, registry.models_root(args.models_dir)) if warm_start else None
    if args.start_state is None:
        trajectories = curriculum_dir(args, config, probe.folder('trajectories'))
        fallback = check_task(config, args.states_dir, trajectories,
                              log=lambda line: print(line, file=sys.stderr, flush=True))
        for door, why in fallback.items():
            print(f"{specialist}: seed door {door} keeps the hp and bombs draws: {why}", file=sys.stderr, flush=True)
        # 2.0.3.0: a start inside a room without the watch is reported, not refused (an owner question).
        if (note := watch_note(config, trajectories)) is not None:
            print(f"note: {note}", file=sys.stderr, flush=True)
    else:
        check_route_tables(config, args.states_dir, args.start_state)
    missing = [path for path in args.demos or () if not Path(path).is_file()]
    if missing:
        raise MissingInput(f"--demos {', '.join(missing)}: no such file")
    args.demos, args.demo_coeff, demo_groups = demo_recipe([] if args.no_task_demos else [task_demos(config)],
                                                           args.demos, args.demo_coeff)
    if args.demos and args.best_of_n > 0:
        raise SystemExit("the task's demos and --best-of-n both fill the cloning term (--no-task-demos leaves the "
                         "task's out)")
    recipe = recipe_manifest(args, config, source, probe.folder('trajectories'), demo_groups)
    recipe['sources'] = {'models': registry.models_source(args.models_dir), **sources}
    if args.same_recipe_as:
        check_same_recipe(recipe, args.same_recipe_as, args.except_)
    announce('train', work(train_steps=args.iterations * steps_per_iteration(args)), specialist, card_setup(args))
    where = where_to(args, task)
    run_id = where.run.name if where.run is not None else args.run_id or registry.new_run_id()
    out_dir = registry.run_dir(specialist, run_id, where.root)
    events, plan = open_events(args, specialist, run_id, out_dir, argv)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        summary = _train(args, specialist, run_id, where, out_dir, events, recipe)
    except Exception as error:
        events.emit('error', message=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        events.emit('train_end', status='error')
        if plan is not None:
            events.emit('end', status='error', message=f"{type(error).__name__}: {error}")
            plan.update_run(0, status='error')
            plan.finish('failed')
        if where.run is not None:
            print(f"[train] store run {where.run.identity} stays open (continue it: --resume {where.run.identity})",
                  flush=True)
        raise
    if where.run is not None:
        end_store_run(where, summary)
    if plan is not None:
        events.emit('end', **summary)
        plan.update_run(0, **summary)
        plan.finish('interrupted' if summary['status'] == 'interrupted' else 'completed')
    return out_dir


def end_store_run(where: Where, summary: dict):
    """Seals the store run of a training that ended (completed, stopped early) and keeps its summary row; an
    interrupted one stays open for ``--resume``."""
    run = where.run
    if summary['status'] == 'interrupted' or not (run.path / registry.CHECKPOINT_NAME).is_file():
        print(f"[train] store run {run.identity} stays open: continue it with --resume {run.identity}", flush=True)
        return
    sealed = store.seal_run(run)
    stats = run.path / 'train.stats.json'        # run_stats.TRAIN_NAME: the run's own statistics, sealed with it
    store.record_summary('train', run.identity, run=run.identity, team=where.team and where.team['name'],
                         data=where.records(),
                         summary=json.loads(stats.read_text(encoding='utf-8')) if stats.is_file() else None,
                         result={'status': summary['status'], 'iterations': summary['iterations']})
    print(f"[train] sealed store run {run.identity} (ckpt.pt sha1 {sealed['sha1']}, act {sealed['act']})", flush=True)
# A data set of this training against the promoted run's of the family: a note past this share of difference.
DATA_SHARE = 0.1
CONTINUATION_SIL = 0.1          # AGENTS.md: continuations of trained models pass --sil-coeff 0.1


def recipe_flags(args, config, recipe: dict, start_iteration: int, root):
    """The training's own flags (``jobs.flag``, round 40): a continuation without ``--sil-coeff 0.1`` (a note), and
    each data set (seed states, harvested states, curriculum files) against the family's promoted run's manifest on
    the task's route: none where it drew some is red, a count off by more than ``DATA_SHARE`` a note."""
    if start_iteration > 0 and args.sil_coeff != CONTINUATION_SIL:
        flag('continuation-sil', f"a continuation from iteration {start_iteration} with --sil-coeff {args.sil_coeff} "
                                 f"(continuations pass {CONTINUATION_SIL}, AGENTS.md)", level='note')
    routes = config.to_dict().get('state_routes') or [None]
    try:
        promoted = registry.run_dir(config.name, registry.promoted_run(config.name, root, routes[0]), root)
        theirs = manifest.read(promoted)
    except (FileNotFoundError, ValueError):
        return
    for name, field in (('start_states', 'count'), ('harvested', 'count'), ('curriculum', 'tracks')):
        mine = (recipe['data'].get(name) or {}).get(field)
        reference = (theirs.get('data', {}).get(name) or {}).get(field)
        if mine is None or not reference:
            continue
        if mine == 0:
            flag(f'no-{name.replace("_", "-")}', f"this training draws 0 {name.replace('_', ' ')} where the promoted "
                                                 f"run {promoted.name} drew {reference}")
        elif abs(mine - reference) > DATA_SHARE * reference:
            flag('data-differs', f"{name.replace('_', ' ')}: {mine} here, {reference} for the promoted run "
                                 f"{promoted.name}", level='note')


class RecipeMismatch(Exception):
    """``--same-recipe-as``: this training differs from the named run in more than ``--except`` allows."""


def recipe_manifest(args, config, source: Optional[Path], trajectories_root: Optional[Path] = None,
                    demo_groups: Optional[list[str]] = None) -> dict:
    """The training's manifest (``triforce.manifest``) as far as it is known before it starts: the task, the data it
    draws (``trajectories_root``: ``Where``'s; ``demo_groups``: the demonstration files' groups, ``demos.recipe``),
    the network it starts from, the arguments and the seed (``_train`` adds the pool's seed)."""
    networks = {} if source is None else {'warm_start': manifest.network(source)}
    return manifest.build('train', arguments_=vars(args), seeds={'seed': args.seed},
                          task=manifest.task(config, args.specialist),
                          data=manifest.data(config, args.states_dir, curriculum_dir(args, config, trajectories_root),
                                             args.start_state, args.demos or (), demo_groups),
                          networks=networks, models=manifest.models(args.models_dir))


def check_same_recipe(recipe: dict, reference: str, excepted: list[str]):
    """``--same-recipe-as RUN [--except KEY,...]``: refuses (exit 2) a training whose manifest differs from ``RUN``'s
    in anything but the run's own fields and ``excepted``, printing every difference; what a record from before
    manifests cannot say is printed as unknown and does not refuse."""
    try:
        theirs = manifest.read(reference)
    except ValueError as error:
        raise RecipeMismatch(f"--same-recipe-as {reference}: {error}") from None
    differences, unknown = manifest.same_recipe(recipe, theirs, excepted)
    for entry in unknown:
        print(f"[train] --same-recipe-as: unknown in {reference}: {entry['path']} (this run: "
              f"{manifest.short(entry['a'])})", file=sys.stderr)
    if differences:
        lines = '\n'.join(f"  {d['path']}: {manifest.short(d['a'])} (this run) vs {manifest.short(d['b'])}"
                          for d in differences)
        raise RecipeMismatch(f"--same-recipe-as {reference}: this training differs in {len(differences)} more than "
                             f"--except {','.join(excepted) or '(nothing)'} allows:\n{lines}")


# A run dir's files from an earlier training (``set_aside_previous``); train.log belongs to the caller
# (scripts/train_round.py tees the current run's output into it).
PREVIOUS_RUN_FILES = ('ckpt.pt', 'metrics.jsonl', 'train_summary.json', 'act', 'curriculum.json', 'run.json', 'tb',
                      registry.SNAPSHOTS_NAME, 'selection.json')


def set_aside_previous(out_dir: Path, continuing: bool) -> Optional[Path]:
    """Moves an earlier training's files out of ``out_dir`` into ``<run>.prev-N`` (first free N) so the dir never
    claims the old run's status or metrics; returns that dir, or None when nothing was there.  A same-dir
    ``--load`` continuation (``continuing``) keeps its checkpoint, metrics.jsonl (appended to), curriculum and tb;
    its train_summary.json, act and eval files still go (they describe the old weights)."""
    stale = sorted(path for path in out_dir.iterdir()
                   if path.name in ('train_summary.json', 'act', TRAIN_STATS)
                   or (path.name.startswith('eval') and path.suffix == '.json')
                   or (not continuing and path.name in PREVIOUS_RUN_FILES))
    if not stale:
        return None
    n = 1
    while (aside := out_dir.with_name(f"{out_dir.name}.prev-{n}")).exists():
        n += 1
    aside.mkdir()
    for path in stale:
        path.rename(aside / path.name)
    return aside


def file_previous(out_dir: Path) -> Optional[Path]:
    """A resumed store run's files of its earlier attempt that describe the old weights (``train_summary.json``,
    ``act``, evaluations) filed by this job instead of set aside beside the run; returns where, None for nothing."""
    stale = [path for path in sorted(out_dir.iterdir())
             if path.name in ('train_summary.json', 'act') or (path.name.startswith('eval') and path.suffix == '.json')]
    filed = None
    for path in stale:
        filed = store.file_output(path, 'record', name=f'previous/{path.name}', move=True).parent
    return filed


def harvested_source(args, config) -> dict:
    """Where the run's harvested start states would come from (F069): ``dir``, ``states`` (files there now),
    ``fraction`` (``harvested_fraction``) and ``drawn`` (whether and how resets draw them)."""
    states = len(config.resolve_harvested_states(args.states_dir))
    if args.start_state is not None:
        drawn = "not drawn: --start-state pins every reset"
    elif not config.resolve_start_states(args.states_dir):
        drawn = "drawn on every reset: the specialist has no seed start states"
    elif config.harvested_fraction > 0:
        drawn = f"drawn on {config.harvested_fraction:.0%} of the resets (harvested_fraction)"
    else:
        drawn = "not drawn: harvested_fraction is 0"
    return {'dir': config.harvested_dir(args.states_dir), 'states': states,
            'fraction': config.harvested_fraction, 'drawn': drawn}


def curriculum_tracks(trajectories: Optional[str]) -> Optional[Dict[str, str]]:
    """The curriculum's tracks (``<trajectories>/<track>/trajectory.json``, what the native loader reads) and each
    trajectory.json's modification time (ISO, UTC); None without a curriculum (F131: stale tracks show)."""
    if trajectories is None:
        return None
    return {path.parent.name: datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            .isoformat(timespec='seconds') for path in sorted(Path(trajectories).glob('*/trajectory.json'))}


def with_data(config, where: Where):
    """``config`` reading the store's harvested snapshot (``harvested_states: <snapshot>/<family>``) when the
    training reads one and the yaml names no folder or snapshot of its own (``harvested_snapshot``); else as it is."""
    snapshot = where.snapshot('harvested')
    if snapshot is None or config.harvested_states or config.harvested_snapshot:
        return config
    return config.replace(harvested_states=str(snapshot / config.name))


def _train(args, specialist: str, run_id: str, where: Where, out_dir: Path, events: EventLog, recipe: dict) -> dict:
    """The training run proper; returns the train_end event fields."""
    # pylint: disable=too-many-locals, too-many-statements
    root = where.root
    config = with_data(load_specialist(args.specialist), where)
    network, optimizer_state, start_iteration, start_steps, source, parent = initial_model(args, config,
                                                                                            where.models)
    continued = continued_run_dir(args, source, start_iteration)
    if where.run is None:
        aside = set_aside_previous(out_dir, continuing=continued == out_dir.resolve())
    else:       # a resumed store run: the earlier attempt's summary and evaluations are filed by this job
        aside = file_previous(out_dir)
    if aside is not None:
        print(f"[train] moved the previous files of {out_dir} to {aside}")
    curriculum, trajectories = curriculum_spec(args, config, out_dir, continued, where.folder('trajectories'))
    task = TrainTask(config, str(out_dir), start_state=args.start_state, curriculum=curriculum,
                     states_dir=args.states_dir)

    ppo_config = PPOConfig(target_steps=args.steps_per_update, learning_rate=args.learning_rate,
                           ent_coeff=args.ent_coeff, ent_anneal=args.ent_anneal, shaping_anneal=args.shaping_anneal,
                           demo_bc_coeff=args.demo_coeff if args.demos else 0.0,
                           sil_coeff=args.sil_coeff, sil_value_coeff=args.sil_value_coeff,
                           sil_capacity=args.sil_capacity, search=args.search, search_coeff=args.search_coeff,
                           plr=args.plr, plr_beta=args.plr_beta, plr_rho=args.plr_rho, plr_uniform=args.plr_uniform,
                           ppg=args.ppg, ppg_every=args.ppg_every, ppg_aux_epochs=args.ppg_aux_epochs,
                           ppg_clone_coeff=args.ppg_clone_coeff)
    ppo = PPO(ppo_config, device=args.device, optimizer_state=optimizer_state)
    check_discount(ppo_config.gamma)

    # Built before the 'start' event so bad start states or trajectories fail the run up front.
    pool_seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(8), 'little') >> 1
    pool = EnvPool(task, num_envs=args.parallel, threads=args.threads, seed=pool_seed)

    harvested = harvested_source(args, config)
    tracks = curriculum_tracks(trajectories)
    recipe['seeds']['pool'] = pool_seed
    if continued == out_dir.resolve() and (out_dir / 'run.json').is_file():
        # A same-dir continuation is the run itself: its parent stays the one its first training recorded.
        earlier = json.loads((out_dir / 'run.json').read_text(encoding='utf-8'))
        parent = earlier.get('parent', parent)
    recorded = {key: value for key, value in vars(args).items() if key not in STORE_ARGS or value}
    stored = {} if where.run is None else {
        'store_run': where.run.identity, 'team': where.team and store.team_record(where.team),
        'data': where.records(), 'store_parent': (store.run_row(where.run) or {}).get('parent')}
    with open(out_dir / 'run.json', 'w', encoding='utf-8') as file:
        json.dump({'args': recorded, 'specialist': specialist, 'run_id': run_id, 'source': source, 'parent': parent,
                   'parameters': network.parameter_count(), 'model_config': network.config.to_dict(),
                   'ppo_config': ppo_config.to_dict(), 'start_iteration': start_iteration,
                   'start_steps': start_steps, 'curriculum': trajectories, 'curriculum_tracks': tracks,
                   'harvested': harvested, 'manifest': recipe, **stored}, file, indent=2,
                  default=str)
    recipe_flags(args, config, recipe, start_iteration, where.models)

    print(f"[train] {specialist} run={run_id} dir={out_dir}")
    print(f"[train] parameters={network.parameter_count():,} "
          f"parallel={args.parallel} threads={args.threads} steps/update={steps_per_iteration(args)} "
          f"device={args.device}"
          + (f" from={source}" if source else ""))
    if steps_per_iteration(args) != args.steps_per_update:
        print(f"[train] note: --steps-per-update {args.steps_per_update} is not a multiple of --parallel "
              f"{args.parallel}; each iteration trains {steps_per_iteration(args)} steps")
    if tracks is not None:
        print(f"[train] curriculum {trajectories}: {len(tracks)} tracks "
              + (', '.join(f"{name} ({mtime})" for name, mtime in tracks.items()) or '(none)'))
    if harvested['states']:
        print(f"[train] warning: {harvested['states']} harvested start states in {harvested['dir']}: "
              f"{harvested['drawn']}", flush=True)
    target_steps = start_steps + args.iterations * steps_per_iteration(args)
    events.emit('start', target_iterations=start_iteration + args.iterations, target_steps=target_steps,
                start_iteration=start_iteration, start_steps=start_steps, steps_per_update=steps_per_iteration(args),
                parallel=args.parallel, threads=args.threads, device=args.device,
                curriculum=trajectories, curriculum_tracks=tracks, harvested=harvested, source=source,
                stop_success=args.stop_success, stop_patience=args.stop_patience, run_dir=str(out_dir),
                pid=os.getpid(), set_aside=str(aside) if aside is not None else None)

    logger = MetricsLogger(str(out_dir))
    state = {'iteration': start_iteration, 'steps': start_steps, 'metrics': {}, 'saved': None,
             'stopped_early': False}
    steps_per_env = args.steps_per_update // args.parallel
    early = EarlyStop(args.stop_success, args.stop_patience,
                      min_iterations=math.ceil(config.max_steps / steps_per_env) + args.stop_patience,
                      seed_states=pool.start_states or None)    # empty: one --start-state pins every reset
    ckpt = registry.checkpoint_path(specialist, run_id, root)

    def refresh_best(collection: int) -> dict:
        """Best-of-N: replaces the BC batch with the current policy's best runs; returns its metrics."""
        best = collect_best(config, network.to_native(), args.best_of_n, args.best_keep,
                            seed=(pool_seed + collection * 1_000_003) % (1 << 62), parallel=args.best_parallel,
                            states_dir=args.states_dir)
        ppo.demo_batch = best.batch if best.steps else None
        ppo.config.demo_bc_coeff = args.best_coeff if best.steps else 0.0
        return {'best/episodes': best.episodes, 'best/success_rate': best.successes / max(1, best.episodes),
                'best/kept': best.kept, 'best/states': best.states, 'best/steps': best.steps}

    best_metrics = refresh_best(0) if args.best_of_n > 0 else {}
    if args.demos:
        groups = manifest.demo_groups(recipe['data'])
        ppo.demo_batch = load_demos(args.demos)
        ppo.demo_weights = row_weights(args.demos, groups)
        drawn = 'every row alike' if groups is None else f'{len(set(groups))} groups, equal shares'
        print(f"[train] demonstrations: {ppo.demo_batch[2].shape[0]} rows from {', '.join(args.demos)} "
              f"(weight {args.demo_coeff}; {drawn})", flush=True)

    def save():
        registry.save_checkpoint(specialist, run_id, network, ppo.optimizer, iterations=state['iteration'],
                                 steps=state['steps'], metrics=state['metrics'], root=root,
                                 split_swing=registry.split_on(config))
        state['saved'] = state['iteration']
        events.emit('checkpoint', iteration=state['iteration'], steps=state['steps'], path=str(ckpt))

    # Confirmed checks: (iteration, mean hearts lost, its SE, mean bomb value, its SE).
    checks: list[tuple[int, float, float, float, float]] = []
    plateau_rules = args.stop_hearts_delta > 0 or args.stop_bombs_delta > 0

    def mean_se(values: list[float]) -> tuple[float, float]:
        mean = sum(values) / len(values) if values else 0.0
        se = (math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1) / len(values))
              if len(values) > 1 else 0.0)
        return mean, se

    def confirm_stop(iteration: int) -> bool:
        """An early-stop proposal: evaluates the current weights (``CONFIRM_EPISODES`` sampled episodes per seed
        start state, in each clips switch state the family plays: ``clips.episode_jobs``); stops only if their
        success >= --stop-success, else the streak starts over.  The evaluation
        ends as soon as its failures rule the threshold out (``aborted``): the decision is the full one's.  A
        confirmed check also has to show that the hearts lost per episode (--stop-hearts-delta) and the bomb value
        per episode (--stop-bombs-delta) stopped improving against every earlier confirmed check (at least
        --stop-check-gap iterations apart), so the first confirmed check never stops."""
        if plateau_rules and checks and iteration < checks[-1][0] + args.stop_check_gap:
            return False        # too soon after the last confirmed check: keep training, keep the streak
        seed = pool_seed + start_iteration + iteration
        states_dir = None if args.states_dir is None else str(args.states_dir)
        planned = len(episode_jobs(config, CONFIRM_EPISODES, states_dir=states_dir))
        failures, aborted = 0, False
        losses: list[float] = []
        values: list[float] = []

        def hopeless(record: dict) -> bool:
            nonlocal failures, aborted
            failures += not record['success']
            losses.append(float(record['start_health']) - float(record['health']))
            values.append(bomb_value(record.get('bombs') or {}))
            aborted = (planned - failures) / planned < args.stop_success
            return aborted

        by_state = success_by_state(config, network.to_native(), CONFIRM_EPISODES, seed=seed,
                                    parallel=args.parallel, threads=args.threads, states_dir=args.states_dir,
                                    act=args.confirm_act, stop=hopeless)
        successes = sum(s for s, _ in by_state.values())
        episodes = sum(e for _, e in by_state.values())
        rate = successes / episodes if episodes else 0.0
        hearts, se = mean_se(losses)
        bombs, bombs_se = mean_se(values)
        # An aborted evaluation's rate is partial and below its upper bound, which is below the threshold.
        confirmed = bool(episodes) and not aborted and rate >= args.stop_success
        hearts_improved = bombs_improved = None
        if confirmed and plateau_rules:
            if args.stop_hearts_delta > 0:
                _, best, best_se, _, _ = min(checks, key=lambda c: c[1]) if checks else (None, 0, 0, 0, 0)
                margin = max(args.stop_hearts_delta, 2 * math.sqrt(se ** 2 + best_se ** 2))
                hearts_improved = not checks or hearts < best - margin
            if args.stop_bombs_delta > 0:
                _, _, _, best, best_se = max(checks, key=lambda c: c[3]) if checks else (None, 0, 0, 0, 0)
                margin = max(args.stop_bombs_delta, 2 * math.sqrt(bombs_se ** 2 + best_se ** 2))
                bombs_improved = not checks or bombs > best + margin
            checks.append((iteration, hearts, se, bombs, bombs_se))
        decision = 'stop' if confirmed and not (hearts_improved or bombs_improved) else 'continue'
        upper = (planned - (episodes - successes)) / planned if planned else 0.0
        print(f"[train] early stop check: evaluation success {rate:.3f} over {episodes} of {planned} episodes, "
              f"hearts lost {hearts:.3f} ± {se:.3f}, bomb value {bombs:+.3f} ± {bombs_se:.3f}"
              + (f" (aborted: at most {upper:.3f} reachable)" if aborted else '')
              + (" (hearts still improving)" if hearts_improved else '')
              + (" (bombs still improving)" if bombs_improved else '') + f" -> {decision}", flush=True)
        events.emit('early_stop_check', iteration=start_iteration + iteration, rate=rate, episodes=episodes,
                    act=args.confirm_act,
                    planned=planned, failures=episodes - successes, aborted=aborted, rate_upper_bound=upper,
                    hearts_lost=hearts, hearts_lost_se=se, hearts_improving=hearts_improved,
                    bomb_value=bombs, bomb_value_se=bombs_se, bombs_improving=bombs_improved,
                    seed=seed, balanced_success_rate=early.balanced, train_rates=early.rates(),
                    states={state: s / e for state, (s, e) in sorted(by_state.items()) if e}, decision=decision)
        if decision != 'stop':
            early.reset()
        return decision == 'stop'

    def on_iteration(result: IterationResult):
        state['iteration'] = start_iteration + result.iteration
        state['steps'] = result.total_steps
        metrics = {**result.rollout.summary(), **result.stats, **best_metrics}
        best_metrics.clear()
        if args.best_of_n > 0 and result.iteration % args.best_every == 0 and result.iteration < args.iterations:
            best_metrics.update(refresh_best(result.iteration // args.best_every))
        stop = early.update([counts for _, counts in result.rollout.cohorts], result.rollout.episodes,
                            metrics.get('in_flight/over_half_budget'))
        if early.balanced is not None:
            metrics['balanced_success_rate'] = early.balanced
        if len(early.balanced_by_switch) > 1:
            for switch, rate in early.balanced_by_switch.items():
                metrics[f'clips_balanced/{switch}'] = rate
        if early.harvested[1]:
            metrics['harvested/episodes'] = early.harvested[1]
            metrics['harvested/success_rate'] = early.harvested[0] / early.harvested[1]
        if stop:
            stop = confirm_stop(result.iteration)
        state['metrics'] = metrics
        with interrupts_held():                 # a SIGTERM waits for the line of metrics
            logger.log(state['iteration'], state['steps'], metrics)
        print(f"[train] iter={state['iteration']} steps={state['steps']} " + format_summary(metrics), flush=True)
        elapsed = time.time() - started
        fraction = result.iteration / args.iterations
        job_progress(state['steps'] - start_steps, target_steps - start_steps, 'steps', specialist)
        speed.update(state['steps'] - start_steps, metrics.get('charts/rollout_SPS'))
        events.emit('progress', iteration=state['iteration'], iterations=start_iteration + args.iterations,
                    steps=state['steps'], target_steps=target_steps, fraction=round(fraction, 4),
                    elapsed=round(elapsed, 1), sps=round((state['steps'] - start_steps) / elapsed, 1),
                    eta=round(elapsed * (1 - fraction) / fraction, 1),
                    metrics={k: v for k, v in metrics.items() if k in PROGRESS_METRICS
                             or k.startswith('linger/room/')})
        if result.iteration % args.save_every == 0:
            save()
        if args.checkpoint_every > 0 and result.iteration % args.checkpoint_every == 0:
            if state['saved'] != state['iteration']:
                save()
            registry.snapshot_checkpoint(ckpt, state['iteration'], args.checkpoint_keep)
        if stop:
            print(f"[train] early stop: balanced success_rate >= {args.stop_success} for {args.stop_patience} "
                  "iterations, confirmed by an evaluation", flush=True)
            events.emit('early_stop', iteration=state['iteration'], steps=state['steps'],
                        balanced_success_rate=early.balanced)
            state['stopped_early'] = True
            return False
        return True

    started = time.time()
    # The run's steps a second for the queue (round40.md "Steps a second on record"; the Rust actor's network: no
    # look-ahead in this trainer).
    speed = Speed(network_name(network.config.to_dict()), args.parallel, None, total=target_steps - start_steps,
                  began=started)
    status = 'completed'
    try:
        ppo.train(network, pool, args.iterations, callback=on_iteration, start_steps=start_steps,
                  seed=args.seed, episode_budget=config.max_steps)
    except KeyboardInterrupt:
        print("[train] interrupted; saving checkpoint")
        status = 'interrupted'
    finally:
        pool.close()
        if state['iteration'] > start_iteration and state['saved'] != state['iteration']:
            save()              # before the logger: its thread's error surfaces as it closes
        logger.close()

    elapsed = time.time() - started
    trained = state['steps'] - start_steps
    sps = trained / elapsed if elapsed else 0.0
    status = 'early_stop' if state['stopped_early'] else status
    write_json_atomic(out_dir / 'train_summary.json', {
        'status': status, 'iterations': state['iteration'], 'steps': state['steps'],
        'iterations_trained': state['iteration'] - start_iteration, 'steps_trained': trained,
        'stopped_early': state['stopped_early'], 'wall_seconds': elapsed, 'steps_per_second': sps})
    write_train_stats(out_dir)
    print(f"[train] {'interrupted' if status == 'interrupted' else 'done'}: {state['iteration'] - start_iteration} "
          f"iterations, {trained} steps in {elapsed:.1f}s ({sps:.1f} steps/sec); "
          + (f"checkpoint {ckpt}" if ckpt.is_file() else "no checkpoint"))
    summary = {'status': status, 'iterations': state['iteration'],
               'steps': state['steps'], 'wall_seconds': round(elapsed, 1), 'sps': round(sps, 1),
               'checkpoint': str(ckpt) if ckpt.is_file() else None}
    events.emit('train_end', **summary)
    return summary


if __name__ == '__main__':
    sys.exit(cli())

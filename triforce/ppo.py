"""PPO trainer (port of v1 ``ml_ppo``) for one specialist.

Kept from v1: KL early stop, KL rollback (weights *and* optimizer state restored when KL exceeds
``kl_rollback × target_kl``; optionally the learning rate lowered after it, ``PPOConfig.rollback_lr_factor``),
checkpointable optimizer state, per-minibatch advantage normalization, legacy
time-limit termination, optional behavior-cloning term on a fixed batch (``demo_batch``: best-of-N's best runs),
optional self-imitation learning (``SilReplay``; Oh et al., 2018), optional Gumbel expert iteration
(``PPOConfig.search``).

Changed for v2: dict observations, factored (kind, direction, duration) actions, flat masks, frame-aware GAE
(see ``rollout_buffer``), and ``train`` counts PPO *iterations* (one rollout + one optimization each).

Rollouts come from a native ``EnvPool`` (``TrainTask``) in one call per rollout (``Collector``): the pool's worker
threads step their envs ``T`` decisions each, acting with the Rust copy of the network (``ZeldaPolicy.to_native``)
and keyed Gumbel noise (per episode job and decision), and write the env-major buffer (docs/rust-actor.md). Envs
auto-reset and episodes continue across rollouts. ``train`` overlaps each PPO update with the next rollout (the owner,
Nov 9): that rollout acts with the weights from before the update, one update behind (without PLR it starts as soon
as the last one ends, before that one's buffer is readied). The learner recomputes every
step's log-prob, entropy and value with its current torch network (``RolloutBuffer.recompute``), so the update never
mixes the Rust actor's numerics in and its KL budget isn't spent on the lag. Opted-in no-progress truncations add
``gamma ** (frames / 8) * V(final_obs)`` (the actor's value) to that step's reward without crossing the reset.

Expert iteration (better-play §2, docs/rust-actor.md "Search"): with ``search`` the pool runs a Gumbel search on a
share of the decisions, executes its choice and reports its improved policy π' over the joint actions.  Those rows
train the policy by distillation, ``search_coeff · CE(π', π_θ)``, instead of the PPO ratio term (their action is no
sample of π); value loss, entropy bonus and GAE cover every row as before.

Prioritized level replay (better-play §5, ``plr.PrioritizedReplay``): with ``plr`` each finished rollout scores its
room-entry episodes by positive value loss and sets the pool's seed-state weights (``EnvPool.set_start_weights``)
before the next rollout starts.  One rollout of lag: the scores come from the update's input (values recomputed
before it), and an env that resets at a rollout's last step has drawn its start state under the previous weights; the
first rollout uses the pool's own failure-weighted draws.

Phasic policy gradient (better-play §6a, Cobbe et al., 2021; ``PPGStore``, ``PPO.auxiliary_phase``): with ``ppg``
the PPO updates are the policy phase, unchanged.  Each consumed rollout's observations, masks and value targets (the
GAE returns) are kept on CPU; every ``ppg_every`` iterations an auxiliary phase runs ``ppg_aux_epochs`` epochs over
them with ``½(V − R)² + ppg_clone_coeff · KL(π_old ‖ π_θ)`` (π_old: the joint action distributions from before the
phase, an exact KL over the 256 joint actions), then the store is cleared.  The value head is the existing one: the
encoders are shared by both towers, so the extra value epochs reach the shared features and the clone term keeps the
policy where it was.  The phase has its own Adam (the paper's separate optimizer; not checkpointed).
"""

import copy
import random
import threading
import time
from dataclasses import asdict, dataclass
from typing import Callable, Optional

import numpy as np
import torch
from torch import nn

from .metrics import EpisodeTracker, RolloutMetrics
from .lab.auxiliary import aux_loss, held_out
from .lean import GRID_ROW, GRID_TABLE, once_each, take_rows
from .plr import PrioritizedReplay
from .rollout_buffer import RolloutBuffer
from ._native import PBRS_GAMMA


def check_discount(gamma: float):
    """The trainer's discount is the walking potential's (2.0.3.0, fix 7: its terms telescope only under it;
    FableReward82: no caller overrides it today, and one that did would desynchronise silently): refused otherwise.
    Called where a training builds its collector over the real env."""
    if gamma != PBRS_GAMMA:
        raise ValueError(f"gamma {gamma}: the env's walking potential discounts by {PBRS_GAMMA} "
                         f"(env::critic::PBRS_GAMMA); the two must be one number")


DEMO_DEVICE_BYTES = 4 << 30    # demonstration rows above this many bytes stay in host memory (PPO._demo_rows)
# A measurement (Perf56, docs/performance.md "Where a lab training's time goes"): ``TRIFORCE_PPO_SYNC=1`` starts each
# rollout only once the update before it ended, so the rollout and the update are each timed alone. That is another
# training, not only another timing: the next rollout acts with the updated weights (overlapped it acts with the
# weights from before the update, the default since Nov 9). A run records it (``lab.train`` ``training.switches``).
SYNC_ENV = 'TRIFORCE_PPO_SYNC'
SHARED_HEADS_ENV = 'TRIFORCE_PPO_SHARED_HEADS'     # '0': a lab network's minibatch run twice (``minibatch_forward``)
DEMO_ACCURACY_ROWS = 8192      # charts/demo_bc_accuracy reads at most this many rows an update (PPO._demo_accuracy)


@dataclass
class PPOConfig:
    """PPO hyperparameters (v1 defaults)."""
    learning_rate: float = 1e-4
    gamma: float = 0.99
    lam: float = 0.95
    target_steps: int = 4096
    num_epochs: int = 10
    minibatches: int = 4
    clip_coeff: float = 0.2
    ent_coeff: float = 0.01
    # Share of a train() call's iterations, at its end, over which ent_coeff falls linearly to 0 (better-play §6b:
    # less sampling noise in the final policy).  0 = constant.
    ent_anneal: float = 0.0
    # Iterations over which the pool's shaping scale (``EnvPool.shaping``, every non-terminal reward/penalty) falls
    # linearly from its starting value to 0, then stays 0 (better-play §1a outcome fine-tuning).  0 = untouched.
    shaping_anneal: int = 0
    vf_coeff: float = 0.5
    max_grad_norm: float = 0.5
    epsilon: float = 1e-5
    norm_advantages: bool = True
    clip_val_loss: bool = False
    target_kl: Optional[float] = 0.02
    kl_rollback: Optional[float] = 4.0
    # What follows an update the KL guard rolled back (2.0.6.0): the weights and the optimizer are restored, so the
    # next iteration tries the same step size from the same place, and gen7-darknut-5x05/c1 rolled back 87 updates in
    # a row.  Every rolled-back update multiplies the learning rate by ``rollback_lr_factor`` (0.5 halves it, again
    # after each further rollback; 1: off) for the rest of the run, or until ``rollback_lr_clean`` updates in a row
    # were not rolled back, which brings the configured rate back (0: never).  Off by default: not measured yet.
    rollback_lr_factor: float = 1.0
    rollback_lr_clean: int = 0
    demo_bc_coeff: float = 0.0
    # Self-imitation learning (better-play §3): weight of the SIL loss on replayed rows whose λ=1 return beat the
    # critic (0 = off), its value-term weight β, and how many such rows the replay keeps (FIFO).
    sil_coeff: float = 0.0
    sil_value_coeff: float = 0.01
    sil_capacity: int = 32768
    # Gumbel expert iteration (better-play §2): ``EnvPool.rollout``'s ``search`` settings (None = off) and the weight
    # of the distillation loss CE(π', π_θ) on searched rows.
    search: Optional[dict] = None
    search_coeff: float = 1.0
    # Prioritized level replay (better-play §5): seed start states weighted by learning potential (``plr``), with
    # rank temperature β, staleness share ρ and uniform share u.
    plr: bool = False
    plr_beta: float = 0.1
    plr_rho: float = 0.1
    plr_uniform: float = 0.1
    # Phasic policy gradient (better-play §6a): an auxiliary phase every ``ppg_every`` iterations of ``ppg_aux_epochs``
    # epochs over their rollouts, value loss + ``ppg_clone_coeff`` · KL(π_old ‖ π_θ).
    ppg: bool = False
    ppg_every: int = 8
    ppg_aux_epochs: int = 6
    ppg_clone_coeff: float = 1.0

    def to_dict(self) -> dict:
        """Plain-data form for checkpoints/logs."""
        return asdict(self)


@dataclass
class IterationResult:
    """What ``PPO.train`` reports to its callback after each iteration."""
    iteration: int            # 1-based count of iterations completed in this call
    total_steps: int          # env steps trained including any loaded checkpoint's steps
    rollout: RolloutMetrics
    stats: dict               # optimization stats + entropy per head + steps/sec


class Collector:
    """Rollouts from a native pool into env-major ``RolloutBuffer``s, one ``EnvPool.rollout`` call each.

    ``pool`` is a native ``EnvPool`` over a ``TrainTask`` (or anything with its ``num_envs`` / ``obs_spec`` /
    ``rollout`` / ``poll_events`` interface).  Episodes continue across rollouts; the noise that samples each
    action is keyed by the episode's job and decision step (the pool's seed decides the job keys).

    ``start(network)`` exports the network's weights and rolls out on a background thread into the spare of two
    buffers (the GIL is released while the pool steps); ``finish(network, device)`` waits for it, then computes
    values, bootstrap rewards, returns and advantages and makes it ``buffer``. The other buffer stays untouched,
    so an update can read it meanwhile.  ``collect`` is both in a row.  ``search``: the pool's search settings
    (``EnvPool.rollout(search=...)``); the buffers then keep ``search_mask`` and ``search_policy``.  ``episodes``:
    the finished rollout's ``episode`` events.  ``tracker`` (``metrics.EpisodeTracker``, step budget ``budget``)
    follows the episodes across rollouts by their job keys: ``finish`` adds the in-flight and released-cohort
    metrics to the rollout's ``RolloutMetrics`` (``extra``, ``cohorts``).  ``tried``: ``EnvPool.rollout``'s
    ``tried`` settings (the lab's look-ahead labels for candidates not taken; the buffers keep them).  ``spoil_aid``:
    ``EnvPool.rollout``'s (None, 'label' or 'act': the spoil aid, a teacher aid, ``docs/spoil-aid.md``; the buffers
    keep its verdicts), and so ``hit_aid`` (the hit aid's settings, docs/rust-actor.md "The hit aid").  A recurrent
    network (``LabNet.recurrent``) is readied in sequence order (``RolloutBuffer.recompute_sequence``, sequences of
    ``chunk_length``) from the state the last rollout ended with (``carry``, per env). ``pinned``: the buffers'
    observations in page-locked memory (``RolloutBuffer.upload``, the lean update's).
    """

    def __init__(self, pool, memory_length: int, gamma: float, lam: float, search: Optional[dict] = None,
                 budget: Optional[int] = None, tried: Optional[dict] = None, chunk_length: int = 16,
                 spoil_aid: Optional[str] = None, pinned: bool = False, hit_aid: Optional[dict] = None):
        # pylint: disable=too-many-arguments, too-many-positional-arguments
        self.pool = pool
        self.n_envs = pool.num_envs
        self.search = search
        self.tried = tried
        self.spoil_aid = spoil_aid
        self.hit_aid = hit_aid
        self.gamma, self.lam = gamma, lam
        self.chunk_length = chunk_length
        self.carry = None
        self.pinned = pinned
        self._buffers = [self._new_buffer(memory_length) for _ in range(2)]
        self.tracker = EpisodeTracker(budget)
        self._views = [buffer.rollout_buffers() for buffer in self._buffers]
        self._next = 0
        self.buffer = self._buffers[1]
        self.episodes: list = []
        self._thread: Optional[threading.Thread] = None
        self._result: dict = {}
        self.rollout_seconds = 0.0
        self.recompute_seconds = 0.0

    def _new_buffer(self, memory_length: int) -> RolloutBuffer:
        return RolloutBuffer(memory_length, self.n_envs, self.pool.obs_spec, self.gamma, self.lam,
                             search=self.search is not None,
                             tried=0 if self.tried is None else int(self.tried['candidates']),
                             spoil=self.spoil_aid is not None, pinned=self.pinned,
                             hit=self.hit_aid is not None)

    def resize(self, memory_length: int):
        """The next rollout (``start``) takes ``memory_length`` decisions an env (the lab's sampling across
        families); the buffer an update may still read (``buffer``) is left alone."""
        if self._thread is not None:
            raise RuntimeError("a rollout is running")
        if self._buffers[self._next].memory_length != memory_length:
            self._buffers[self._next] = self._new_buffer(memory_length)
            self._views[self._next] = self._buffers[self._next].rollout_buffers()

    def start(self, network: nn.Module):
        """Starts the next rollout with ``network``'s current weights."""
        if self._thread is not None:
            raise RuntimeError("a rollout is already running")
        policy, index = network.to_native(), self._next
        self._result = {}

        def run():
            began = time.time()
            search = {} if self.search is None else {'search': self.search}
            if self.tried is not None:
                search['tried'] = self.tried
            if self.spoil_aid is not None:
                search['spoil_aid'] = self.spoil_aid
            if self.hit_aid is not None:
                search['hit_aid'] = self.hit_aid
            try:
                self.pool.rollout([policy], self._buffers[index].memory_length, self._views[index], **search)
            except BaseException as err:  # pylint: disable=broad-exception-caught
                self._result['error'] = err
            self._result['seconds'] = time.time() - began

        self._thread = threading.Thread(target=run, name='rollout', daemon=True)
        self._thread.start()

    def wait(self):
        """Waits for the running rollout (if any); re-raises its error."""
        if self._thread is None:
            return
        self._thread.join()
        self._thread = None
        if 'error' in self._result:
            raise self._result['error']

    def finish(self, network: nn.Module, device) -> RolloutMetrics:
        """Waits for the rollout ``start`` began and readies its buffer (now ``buffer``) for an update:
        ``take`` then ``ready``."""
        self.take()
        return self.ready(network, device)

    def take(self):
        """Waits for the rollout ``start`` began and makes its buffer ``buffer`` and its episode events ``episodes``.
        The next ``start`` may come before ``ready``: it fills the other buffer."""
        self.wait()
        self.rollout_seconds = self._result['seconds']
        self.buffer = self._buffers[self._next]
        self._next = 1 - self._next
        # By env, each env's in step order (the sort is stable): the pool appends events as each env's job finishes,
        # so the raw order follows thread timing, and PLR's EMA and staleness clock depend on the order.
        self.episodes = sorted((e for e in self.pool.poll_events() if e['type'] == 'episode'), key=lambda e: e['env'])

    def ready(self, network: nn.Module, device) -> RolloutMetrics:
        """Readies the taken ``buffer`` for an update (the learner's log-probs and values, returns) and returns its
        metrics."""
        buffer = self.buffer
        began = time.time()
        if getattr(network, 'recurrent', False):
            last_values, self.carry = buffer.recompute_sequence(network, device, self.carry, self.chunk_length)
        else:
            last_values = buffer.recompute(network, device)
        self.recompute_seconds = time.time() - began
        buffer.add_bootstrap()
        buffer.compute_returns(last_values)
        return self.measure()

    def measure(self) -> RolloutMetrics:
        """The readied ``buffer``'s metrics (its steps and episodes; ``tracker`` follows them)."""
        buffer, events = self.buffer, self.episodes
        metrics = RolloutMetrics()
        metrics.add_steps(buffer.actions.reshape(-1, 3).numpy(), buffer.frames.reshape(-1).numpy(),
                          buffer.interrupts.reshape(-1).numpy())
        for event in events:
            metrics.add_episode(event['info'])
        metrics.cohorts, metrics.extra = self.tracker.update(buffer.jobs.numpy(), buffer.steps.numpy(),
                                                             buffer.dones[:, -1].numpy() > 0, events)
        return metrics

    def collect(self, network: nn.Module, device) -> RolloutMetrics:
        """One rollout, waited for: ``start`` then ``finish``."""
        self.start(network)
        return self.finish(network, device)


class SilReplay:
    """Self-imitation replay (Oh et al., 2018): the rollout rows whose Monte-Carlo return beat the critic.

    ``add`` takes a readied ``RolloutBuffer`` (values recomputed by the learner, rewards bootstrapped) and keeps
    the rows with λ = 1 return R > V(s) (``RolloutBuffer.monte_carlo_returns``): observation, mask, action and R,
    in a ring of ``capacity`` rows on ``device`` (the oldest are overwritten first).  ``sample`` draws rows uniformly
    without replacement (the draw on CPU, the gather on ``device``: every PPO minibatch samples, and a CPU gather plus
    copy per minibatch stalled the GPU queue and woke torch's OpenMP pool).
    """

    def __init__(self, capacity: int, device='cpu'):
        self.capacity = capacity
        self.device = torch.device(device)
        self.size = 0
        self._next = 0
        self.obs: dict = {}
        self.masks = self.actions = self.returns = None

    def __len__(self) -> int:
        return self.size

    def add(self, buffer: RolloutBuffer) -> float:
        """Stores ``buffer``'s rows with R > V; returns their share of the rollout's rows."""
        length = buffer.memory_length
        returns, gaps = buffer.monte_carlo_returns()
        keep = (gaps > 0).reshape(-1)
        count = int(keep.sum())
        if count:
            rows = {key: value[:, :length].reshape(-1, *value.shape[2:])[keep]
                    for key, value in buffer.observation.items()}
            self._write(rows, buffer.masks[:, :length].reshape(-1, buffer.masks.shape[-1])[keep],
                        buffer.actions.reshape(-1, 3)[keep], returns.reshape(-1)[keep])
        return count / keep.numel()

    def _write(self, obs: dict, masks, actions, returns):
        def ring(value):
            return torch.empty(self.capacity, *value.shape[1:], dtype=value.dtype, device=self.device)

        if self.masks is None:
            self.obs = {key: ring(value) for key, value in obs.items()}
            self.masks, self.actions, self.returns = ring(masks), ring(actions), ring(returns)
        count = returns.shape[0]
        skip = max(0, count - self.capacity)            # more new rows than capacity: only the newest fit
        positions = ((self._next + torch.arange(skip, count)) % self.capacity).to(self.device)
        for key, value in obs.items():
            self.obs[key][positions] = value[skip:].to(self.device)
        self.masks[positions] = masks[skip:].to(self.device)
        self.actions[positions] = actions[skip:].to(self.device)
        self.returns[positions] = returns[skip:].to(self.device)
        self._next = (self._next + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def sample(self, count: int, device):
        """``(obs, masks, actions, returns)`` of ``min(count, len(self))`` uniformly drawn rows on ``device``."""
        pick = torch.randperm(self.size)[:count].to(self.device)
        return ({key: value[pick].to(device) for key, value in self.obs.items()}, self.masks[pick].to(device),
                self.actions[pick].to(device), self.returns[pick].to(device))


class PPGStore:
    """Phasic policy gradient's auxiliary-phase data: the observations, masks and value targets (GAE returns) of the
    rollouts since the last auxiliary phase, copied to CPU (the collector reuses its buffers)."""

    def __init__(self):
        self.rollouts: list[tuple[dict, torch.Tensor, torch.Tensor]] = []

    def __len__(self) -> int:
        return len(self.rollouts)

    def add(self, buffer: RolloutBuffer):
        """Keeps ``buffer``'s rows (a readied buffer: returns computed)."""
        length = buffer.memory_length
        obs = {key: value[:, :length].reshape(-1, *value.shape[2:]).clone()
               for key, value in buffer.observation.items()}
        masks = buffer.masks[:, :length].reshape(-1, buffer.masks.shape[-1]).clone()
        self.rollouts.append((obs, masks, buffer.returns.reshape(-1).clone()))

    def batch(self, device) -> tuple[dict, torch.Tensor, torch.Tensor]:
        """Every stored row on ``device``: ``(obs, masks, returns)``."""
        obs = {key: torch.cat([rollout[0][key] for rollout in self.rollouts]).to(device)
               for key in self.rollouts[0][0]}
        return (obs, torch.cat([rollout[1] for rollout in self.rollouts]).to(device),
                torch.cat([rollout[2] for rollout in self.rollouts]).to(device))

    def clear(self):
        """Drops the stored rollouts."""
        self.rollouts.clear()


class PPO:
    """PPO with factored heads and frame-aware GAE."""

    def __init__(self, config: Optional[PPOConfig] = None, device='cpu', optimizer_state=None, demo_batch=None):
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self._pending_optimizer_state = optimizer_state
        self.demo_batch = demo_batch
        self.demo_weights = None                   # each demo row's chance to be drawn (demos.row_weights); None: even
        self._demo_placed = None                   # demo_batch where optimize reads it (see _demo_rows)
        self._demo_weights_placed = None           # demo_weights on the device (see _demo_rows)
        self._demo_accuracy_draws = 0              # seeds the accuracy sample (its own generator)
        self.total_steps = 0
        self.ent_coeff = self.config.ent_coeff     # this update's entropy bonus (ent_anneal lowers it)
        self.sil: Optional[SilReplay] = None       # created by the first optimize with sil_coeff > 0
        self.ppg: Optional[PPGStore] = None        # created by the first train() with ppg
        self.aux_optimizer: Optional[torch.optim.Optimizer] = None
        # The learning rate's scale after rolled-back updates (``PPOConfig.rollback_lr_factor``; 1: the configured
        # rate) and the updates in a row since the last rollback; a checkpoint keeps both (``lr_state``).
        self.lr_scale = 1.0
        self.clean_updates = 0
        # Imitation of teachers (triforce.lab): weight of KL(teacher ‖ π_θ) on rows whose batch carries
        # ``teacher_joint`` (and of ½(V − V_teacher)² with ``teacher_value``); the lab's schedule sets it per update.
        self.teacher_coeff = 0.0
        self.teacher_value_coeff = 0.0
        # Rehearsal (triforce.lab.rehearse): KL(teacher ‖ π_θ) on stored teacher-labelled rows of tasks that are not
        # in the rollout, ``rehearsal_coeff`` per minibatch, so they are not forgotten.
        self.rehearsal = None
        self.rehearsal_coeff = 0.0
        # The weight of ½(V − V_teacher)² on the same rows (docs/lab.md "Rehearsal"; 0: the values drift with the rest).
        self.rehearsal_value_coeff = 0.0
        # Auxiliary targets (triforce.lab.auxiliary): losses on a lab network's named auxiliary outputs; and
        # what readies them (None: off).
        self.aux_losses: list = []
        self.lean = 0       # the lean update's level (triforce.lean; the lab trainer sets it with its collector's)

    def _demo_rows(self, minibatch_size: int):
        """The demonstration rows where an update reads them, placed once.  On the device when they fit in one
        minibatch or are at most ``DEMO_DEVICE_BYTES``, whatever else is there, so one recipe is one size: each
        minibatch's sample is gathered on the device; else in host memory, each sample moved as it is drawn (round
        28: a gather from host memory per minibatch cost several seconds an update). At the lean update's level 2 the
        rows on the device hold their grids' numbers."""
        if self._demo_placed is None:
            obs, masks, targets = self.demo_batch
            size = sum(t.numel() * t.element_size() for t in (*obs.values(), masks, targets))
            if targets.shape[0] <= minibatch_size or size <= DEMO_DEVICE_BYTES:
                obs, masks, targets = ({k: v.to(self.device) for k, v in obs.items()}, masks.to(self.device),
                                       targets.to(self.device))
                if self.lean >= 2:
                    table, number = once_each(obs.pop('grid'))
                    obs = {**obs, GRID_ROW: number, GRID_TABLE: table}
            self._demo_placed = (obs, masks, targets)
            if self.demo_weights is not None:
                self._demo_weights_placed = self.demo_weights.to(self.device, torch.float32)
        return self._demo_placed

    def _demo_accuracy(self, network, demo, minibatch_size: int) -> float:
        """``charts/demo_bc_accuracy``: every row of a batch of at most ``DEMO_ACCURACY_ROWS`` rows; of a larger one
        a sample of that many, drawn by a generator of its own (the update's random stream is not touched).  Round
        28: the pass over all 196k rows of darknut's two files was 190 forward passes an update, most of its time."""
        obs, masks, targets = demo
        rows = targets.shape[0]
        if rows > DEMO_ACCURACY_ROWS:
            generator = torch.Generator().manual_seed(self._demo_accuracy_draws)
            self._demo_accuracy_draws += 1
            pick = torch.randperm(rows, generator=generator)[:DEMO_ACCURACY_ROWS].to(targets.device)
            obs, masks, targets = take_rows(obs, pick), masks[pick], targets[pick]
        predicted = torch.cat([
            network.get_action({k: v.to(self.device) for k, v in take_rows(obs, part).items()},
                               masks[part].to(self.device),
                               deterministic=True).to(targets.device)
            for part in torch.split(torch.arange(targets.shape[0], device=targets.device), minibatch_size)])
        return compute_demo_accuracy(predicted, targets)

    # ------------------------------------------------------------------ optimizer

    def setup_optimizer(self, network: nn.Module) -> torch.optim.Optimizer:
        """Creates the Adam optimizer for network (restoring checkpointed state if given)."""
        network.to(self.device)
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(network.parameters(), lr=self.config.learning_rate * self.lr_scale,
                                              eps=self.config.epsilon)
            if self._pending_optimizer_state is not None:
                self.optimizer.load_state_dict(self._pending_optimizer_state)
                self._pending_optimizer_state = None
                for group in self.optimizer.param_groups:
                    group['lr'] = self.config.learning_rate * self.lr_scale
                for state in self.optimizer.state.values():
                    for key, value in state.items():
                        if isinstance(value, torch.Tensor) and key != 'step':
                            state[key] = value.to(self.device)
        return self.optimizer

    def lr_state(self) -> dict:
        """What a checkpoint keeps of the learning rate lowered after rollbacks (``restore_lr``)."""
        return {'scale': self.lr_scale, 'clean': self.clean_updates}

    def restore_lr(self, state: Optional[dict]):
        """A resumed run's ``lr_state`` (None: a checkpoint without one, the configured rate)."""
        if state:
            self.lr_scale, self.clean_updates = float(state['scale']), int(state['clean'])
            self._set_lr()

    def _set_lr(self):
        if self.optimizer is not None:
            for group in self.optimizer.param_groups:
                group['lr'] = self.config.learning_rate * self.lr_scale

    def _lr_after(self, rolled_back: bool):
        """The next update's learning rate (``PPOConfig.rollback_lr_factor``): the scale times the factor after a
        rolled-back update; back to the configured rate once ``rollback_lr_clean`` updates in a row passed."""
        cfg = self.config
        if rolled_back:
            self.lr_scale *= cfg.rollback_lr_factor
            self.clean_updates = 0
        elif self.lr_scale < 1.0 and cfg.rollback_lr_clean > 0:
            self.clean_updates += 1
            if self.clean_updates >= cfg.rollback_lr_clean:
                self.lr_scale, self.clean_updates = 1.0, 0
        self._set_lr()

    # ------------------------------------------------------------------ training loop

    def train(self, network: nn.Module, pool, iterations: int, callback: Optional[Callable] = None,
              start_steps: int = 0, seed: Optional[int] = None, episode_budget: Optional[int] = None,
              collector=None) -> nn.Module:
        """Runs ``iterations`` rounds of (collect ``target_steps`` env steps across ``pool``'s envs, optimize).

        Args:
            pool: a native ``EnvPool`` over a ``TrainTask`` (the caller owns and closes it).
            callback: called with an ``IterationResult`` after each iteration; return False to stop.
            seed: seeds the training RNGs (action sampling, minibatch order); the pool has its own seed.
            episode_budget: the env's step limit (``max_steps``), for ``in_flight/over_half_budget``.
            collector: what rolls out instead of a ``Collector`` over ``pool`` (``lab.MultiCollector``: several
                families' pools; same interface); ``pool`` is then only asked for ``num_envs``.
        """
        # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals
        cfg = self.config
        anneal = max(0, min(iterations, round(cfg.ent_anneal * iterations)))
        steps_per_env = max(1, cfg.target_steps // pool.num_envs)
        self.setup_optimizer(network)
        self.total_steps = start_steps
        if seed is not None:
            torch.manual_seed(seed)
            seed = torch.initial_seed()
            random.seed(seed)
            np.random.seed(seed % (1 << 32))

        # Iteration k (1-based) rolls out with shaping start * max(0, 1 - (k-1)/N); set before its collector.start.
        shaping_start = pool.shaping if cfg.shaping_anneal > 0 and hasattr(pool, 'set_shaping') else None

        def shaping_for(k: int) -> Optional[float]:
            if shaping_start is None:
                return None
            scale = shaping_start * max(0.0, 1.0 - (k - 1) / cfg.shaping_anneal)
            pool.set_shaping(scale)
            return scale

        plr = PrioritizedReplay(pool.start_states, beta=cfg.plr_beta, rho=cfg.plr_rho,
                                uniform=cfg.plr_uniform) if cfg.plr else None
        collector = collector or Collector(pool, steps_per_env, cfg.gamma, cfg.lam, cfg.search, budget=episode_budget)
        start = time.time()
        cpu_mark = time.process_time()      # the process's CPU (every thread) an iteration: ``charts/cpu_seconds``
        steps_this_run = 0
        sync = sync_rollouts()
        shaping = shaping_for(1)
        collector.start(network)
        try:
            for iteration in range(1, iterations + 1):
                wait_start = time.time()
                collector.take()
                wait_time = time.time() - wait_start
                rollout_shaping = shaping
                # The next rollout acts with these weights while the buffer is readied and the update below changes
                # them. Without PLR it starts at once: readying the buffer (the learner's recompute, returns) needs
                # the same weights, and the envs no longer idle through it. PLR's next weights need the advantages.
                started = plr is None and iteration < iterations and not sync
                if started:
                    shaping = shaping_for(iteration + 1)
                    collector.start(network)
                ready_start = time.time()
                rollout = collector.ready(network, self.device)
                wait_time += time.time() - ready_start
                buffer = collector.buffer
                plr_stats = {}
                if plr is not None:     # this rollout's scores weigh the next rollout's seed states
                    scored = plr.update(buffer.jobs.numpy(), buffer.advantages.numpy(), collector.episodes)
                    weights = plr.weights()
                    pool.set_start_weights(weights)
                    plr_stats = {**plr.stats(weights), 'plr/scored_episodes': scored}
                if not started and not sync and iteration < iterations:
                    shaping = shaping_for(iteration + 1)
                    collector.start(network)

                batch_steps = buffer.rows
                steps_this_run += batch_steps
                self.total_steps += batch_steps

                optimize_start = time.time()
                # entropy bonus: constant, then down to 0 at the last iteration over the final `anneal` ones
                left = iterations - iteration
                self.ent_coeff = cfg.ent_coeff * (min(1.0, left / anneal) if anneal else 1.0)
                stats = self.optimize(network, buffer)
                if cfg.ppg:     # phasic policy gradient: keep the rollout; every ppg_every-th one, an auxiliary phase
                    if self.ppg is None:
                        self.ppg = PPGStore()
                    self.ppg.add(buffer)
                    if len(self.ppg) >= cfg.ppg_every:
                        stats.update(self.auxiliary_phase(network))
                if sync and iteration < iterations:
                    stats['charts/optimize_seconds'] = time.time() - optimize_start
                    shaping = shaping_for(iteration + 1)
                    collector.start(network)
                elapsed = time.time() - start
                rollout_time = collector.rollout_seconds
                stats['charts/SPS'] = steps_this_run / elapsed if elapsed > 0 else 0.0
                stats['charts/rollout_SPS'] = batch_steps / rollout_time if rollout_time > 0 else 0.0
                stats['charts/rollout_seconds'] = rollout_time
                stats['charts/rollout_wait_seconds'] = wait_time
                stats['charts/recompute_seconds'] = collector.recompute_seconds
                # The largest absolute reward a step was paid this rollout (Dec 22: an unbounded walking term trained
                # three generations of the 7x0d teacher unseen; the env's own guard runs in debug builds only).
                stats['charts/reward_abs_max'] = buffer.reward_abs_max
                stats.setdefault('charts/optimize_seconds', time.time() - optimize_start)
                cpu_now = time.process_time()
                stats['charts/cpu_seconds'] = cpu_now - cpu_mark
                cpu_mark = cpu_now
                if rollout_shaping is not None:
                    stats['charts/shaping_scale'] = rollout_shaping
                stats.update(plr_stats)

                if callback is not None:
                    if callback(IterationResult(iteration, self.total_steps, rollout, stats)) is False:
                        break
        finally:
            collector.wait()    # a rollout started for an iteration that won't run is discarded
        return network

    # ------------------------------------------------------------------ optimization

    def optimize(self, network: nn.Module, buffer: RolloutBuffer) -> dict:
        """One PPO update over the buffer.  Returns loss/KL/entropy stats.  All-or-nothing: an exception mid-update
        (an interrupt included) restores the weights and optimizer state from before it, then re-raises.

        Rows the search chose (``buffer.search_mask``) train the policy by distillation toward the search's π'
        instead of the clipped ratio term (and stay out of its KL/clipfrac stats)."""
        # pylint: disable=too-many-locals, too-many-statements, too-many-branches
        cfg = self.config
        optimizer = self.setup_optimizer(network)
        learning_rate, lr_scale = optimizer.param_groups[0]['lr'], self.lr_scale     # this update's
        network.to(self.device)
        network.train()

        batch = buffer.flatten(self.device)
        b_obs, b_masks, b_actions = batch['obs'], batch['masks'], batch['actions']
        b_logprobs, b_values = batch['logprobs'], batch['values']
        b_advantages, b_returns = batch['advantages'], batch['returns']
        batch_size = b_actions.shape[0]
        minibatch_size = max(1, batch_size // cfg.minibatches)
        b_searched, b_search_policy = batch.get('search_mask'), batch.get('search_policy')    # None without search
        b_teacher, b_teacher_value = batch.get('teacher_joint'), batch.get('teacher_value')   # None without teachers
        b_teacher_weight = batch.get('teacher_weight')        # per row (lab: --teacher-weight); None: 1 everywhere
        teacher_kl = torch.tensor(0.0)
        rehearse_kl = torch.tensor(0.0)
        rehearse_value_gap = torch.tensor(0.0)

        demo = None
        if self.demo_batch is not None and cfg.demo_bc_coeff > 0:
            demo = self._demo_rows(minibatch_size)
        demo_bc_loss = torch.tensor(0.0)

        sil = None
        if cfg.sil_coeff > 0:
            if self.sil is None:
                self.sil = SilReplay(cfg.sil_capacity, self.device)
            sil = self.sil
        sil_positive_share = sil.add(buffer) if sil is not None else 0.0
        sil_policy_loss = sil_value_loss = torch.tensor(0.0)
        # The hit head on this rollout before it trains on it (held out from every earlier update).
        held_stats = held_out(self.aux_losses, network, batch) if self.aux_losses and not getattr(
            network, 'recurrent', False) else {}

        # The update is all-or-nothing: an exception (an interrupt included) restores this snapshot, as does the KL
        # rollback.
        rollback_threshold = cfg.target_kl * cfg.kl_rollback if cfg.kl_rollback and cfg.target_kl else None
        saved_state = {k: v.detach().clone() for k, v in network.state_dict().items()}
        saved_optimizer = copy.deepcopy(optimizer.state_dict())

        clipfracs = []
        approx_kl = old_approx_kl = torch.tensor(0.0)
        pg_loss = v_loss = entropy_loss = torch.tensor(0.0)
        kl_exceeded = False
        epochs_run = 0
        updates = 0
        try:
            # A recurrent network trains on sequences of `chunk_length` rows from their stored start states (truncated
            # back-propagation through time): minibatches of whole sequences.
            sequence = batch.get('chunk_states')
            length = batch_size // sequence.shape[0] if sequence is not None else 1
            units = batch_size // length
            for _ in range(cfg.num_epochs):
                if kl_exceeded:
                    break
                epochs_run += 1
                order = torch.randperm(units, device=self.device)
                # Exactly `minibatches` near-equal parts (sizes differ by at most 1): no tiny tail minibatch.
                for part in torch.tensor_split(order, min(cfg.minibatches, units)):
                    mb = (part[:, None] * length + torch.arange(length, device=self.device)).reshape(-1)
                    mb_obs = take_rows(b_obs, mb)
                    out, joint_of = minibatch_forward(network, mb_obs, b_masks[mb], b_actions[mb],
                                                      None if sequence is None else (batch['starts'][mb],
                                                                                     sequence[part]))

                    # The PPO term covers the rows the policy sampled; searched rows executed the search's choice.
                    pg_rows, searched = slice(None), None
                    if b_searched is not None:
                        searched = mb[b_searched[mb]]
                        pg_rows = ~b_searched[mb]
                    logratio = out.log_prob[pg_rows] - b_logprobs[mb][pg_rows]
                    ratio = logratio.exp()
                    if logratio.numel():
                        with torch.no_grad():
                            old_approx_kl = (-logratio).mean()
                            approx_kl = ((ratio - 1) - logratio).mean()
                            clipfracs.append(((ratio - 1.0).abs() > cfg.clip_coeff).float().mean())

                        mb_adv = b_advantages[mb][pg_rows]
                        if cfg.norm_advantages and mb_adv.numel() > 1:
                            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                        pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coeff,
                                                                                    1 + cfg.clip_coeff)).mean()
                    else:
                        pg_loss = torch.zeros((), device=self.device)

                    new_value = out.value.view(-1)
                    if cfg.clip_val_loss:
                        clipped = b_values[mb] + torch.clamp(new_value - b_values[mb], -cfg.clip_coeff,
                                                             cfg.clip_coeff)
                        v_loss = 0.5 * torch.max((new_value - b_returns[mb]) ** 2,
                                                 (clipped - b_returns[mb]) ** 2).mean()
                    else:
                        v_loss = 0.5 * (new_value - b_returns[mb]).pow(2).mean()

                    entropy_loss = out.entropy.mean()
                    loss = pg_loss - self.ent_coeff * entropy_loss + cfg.vf_coeff * v_loss
                    if searched is not None and searched.numel():
                        joint = network.joint_log_probs({k: v[searched] for k, v in b_obs.items()},
                                                        b_masks[searched])
                        search_ce = search_cross_entropy(b_search_policy[searched], joint)
                        loss = loss + cfg.search_coeff * search_ce
                    if demo is not None:
                        # a minibatch-sized sample of a large batch, drawn on the device as before (same draws for a
                        # seed) or by the rows' weights; gathered where the rows live
                        pick = demo_pick(demo[2].shape[0], minibatch_size, self._demo_weights_placed, self.device)
                        if pick is not None:
                            pick = pick.to(demo[2].device)
                            demo_lp = demo_log_prob(network,
                                                    {k: v.to(self.device) for k, v in take_rows(demo[0], pick).items()},
                                                    demo[1][pick].to(self.device), demo[2][pick].to(self.device))
                        else:
                            demo_lp = demo_log_prob(network, demo[0], demo[1], demo[2])
                        demo_bc_loss = -demo_lp.mean()
                        loss = loss + cfg.demo_bc_coeff * demo_bc_loss
                    if b_teacher is not None and self.teacher_coeff > 0:
                        weight = None if b_teacher_weight is None else b_teacher_weight[mb]
                        teacher_kl = joint_kl(b_teacher[mb], joint_of(), weight)
                        loss = loss + self.teacher_coeff * teacher_kl
                        if b_teacher_value is not None and self.teacher_value_coeff > 0:
                            value_se = (new_value - b_teacher_value[mb]).pow(2)
                            loss = loss + self.teacher_value_coeff * 0.5 * (
                                value_se if weight is None else value_se * weight).mean()
                    elif b_teacher is not None:
                        # Weight 0 (faded out, no floor): measured, not trained, so ``losses/teacher_kl`` keeps
                        # showing the drift from the teachers (it read 0.0 here, like perfect agreement).
                        with torch.no_grad():
                            teacher_kl = joint_kl(b_teacher[mb], joint_of(),
                                                  None if b_teacher_weight is None else b_teacher_weight[mb])
                    if self.rehearsal is not None and self.rehearsal_coeff > 0:
                        r_obs, r_masks, r_joint, r_value = self.rehearsal.sample(minibatch_size, self.device)
                        if self.rehearsal_value_coeff > 0:
                            joint, value = network.joint_and_value(r_obs, r_masks)
                            gap = value.view(-1) - r_value
                            rehearse_value_gap = gap.detach().abs().mean()
                            loss = loss + self.rehearsal_value_coeff * 0.5 * gap.pow(2).mean()
                        else:
                            joint = network.joint_log_probs(r_obs, r_masks)
                        rehearse_kl = joint_kl(r_joint, joint)
                        loss = loss + self.rehearsal_coeff * rehearse_kl
                    if self.aux_losses:
                        aux_term, aux_stats = aux_loss(self.aux_losses, out.aux, batch, mb, read=False)
                        loss = loss + aux_term
                    if sil is not None and len(sil) > 0:
                        sil_obs, sil_masks, sil_actions, sil_returns = sil.sample(minibatch_size, self.device)
                        sil_out = network.evaluate(sil_obs, sil_masks, sil_actions)
                        sil_gap = torch.clamp(sil_returns - sil_out.value.view(-1), min=0.0)
                        sil_policy_loss = -(sil_out.log_prob * sil_gap.detach()).mean()
                        sil_value_loss = 0.5 * sil_gap.pow(2).mean()
                        loss = loss + cfg.sil_coeff * (sil_policy_loss + cfg.sil_value_coeff * sil_value_loss)

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(network.parameters(), cfg.max_grad_norm)
                    optimizer.step()
                    updates += 1

                    if cfg.target_kl is not None and approx_kl > cfg.target_kl:
                        kl_exceeded = True
                        break
        except BaseException:
            network.load_state_dict(saved_state)
            optimizer.load_state_dict(saved_optimizer)
            raise
        rolled_back = rollback_threshold is not None and bool(approx_kl > rollback_threshold)
        if rolled_back:
            network.load_state_dict(saved_state)
            optimizer.load_state_dict(saved_optimizer)
        if cfg.rollback_lr_factor < 1.0:
            self._lr_after(rolled_back)     # after the restore: it brings the old rate back with the optimizer

        network.eval()
        with torch.no_grad():
            head_stats = network.head_entropies(take_rows(b_obs, slice(None)), b_masks, b_actions)
            demo_accuracy = None
            if demo is not None:
                demo_accuracy = self._demo_accuracy(network, demo, minibatch_size)
            search_stats = {}
            if b_searched is not None:
                # After the update, over every searched row: CE(π', π_θ) and how often their argmaxes agree.
                searched = b_searched.nonzero().squeeze(-1)
                search_stats['charts/search_rows'] = searched.numel() / batch_size
                if searched.numel():
                    joint = network.joint_log_probs({k: v[searched] for k, v in b_obs.items()}, b_masks[searched])
                    target = b_search_policy[searched]
                    search_stats['losses/search_ce'] = search_cross_entropy(target, joint).item()
                    search_stats['charts/search_agreement'] = float(
                        (target.argmax(dim=-1) == joint.argmax(dim=-1)).float().mean())
        network.train()

        placed = self.rehearsal.place(self.device) if self.rehearsal is not None and self.lean else None

        clipfracs = torch.stack(clipfracs).tolist() if clipfracs else []
        var_y = torch.var(b_returns)
        explained_var = float('nan') if var_y == 0 else float(1 - torch.var(b_returns - b_values) / var_y)
        stats = {
            'charts/learning_rate': learning_rate,
            'charts/ent_coeff': self.ent_coeff,
            'losses/value_loss': v_loss.item(),
            'losses/policy_loss': pg_loss.item(),
            'losses/entropy': entropy_loss.item(),
            'losses/old_approx_kl': old_approx_kl.item(),
            'losses/approx_kl': approx_kl.item(),
            'losses/clipfrac': float(sum(clipfracs) / len(clipfracs)) if clipfracs else 0.0,
            'losses/explained_variance': explained_var,
            'losses/kl_rollback': 1.0 if rolled_back else 0.0,
            'losses/kl_early_stop': 1.0 if kl_exceeded else 0.0,
            'losses/epochs': float(epochs_run),
            'losses/updates': float(updates),
            'charts/advantage_mean': float(b_advantages.mean()),
            'charts/return_mean': float(b_returns.mean()),
            **head_stats,
        }
        if cfg.rollback_lr_factor < 1.0:
            stats['charts/lr_scale'] = lr_scale
        if demo is not None:
            stats['losses/demo_bc_loss'] = demo_bc_loss.item()
            stats['charts/demo_bc_accuracy'] = demo_accuracy
            stats['charts/demo_bc_coeff'] = cfg.demo_bc_coeff
        if sil is not None:
            stats['losses/sil_policy_loss'] = sil_policy_loss.item()
            stats['losses/sil_value_loss'] = sil_value_loss.item()
            stats['charts/sil_rows'] = float(len(sil))
            stats['charts/sil_positive_share'] = sil_positive_share
        stats.update(search_stats)
        if self.aux_losses:
            stats.update({name: float(value) for name, value in aux_stats.items()})
            stats.update(held_stats)
        if b_teacher is not None or b_teacher_weight is not None:   # weights alone: no teacher ran, every one is 0
            stats['losses/teacher_kl'] = teacher_kl.item()
            stats['charts/teacher_coeff'] = self.teacher_coeff
        if self.rehearsal is not None:
            stats['losses/rehearse_kl'] = rehearse_kl.item()
            if self.rehearsal_value_coeff > 0:
                stats['losses/rehearse_value_gap'] = rehearse_value_gap.item()
        if placed is not None:
            stats['charts/rehearse_on_card'] = float(placed['card'])
        return stats

    def auxiliary_phase(self, network: nn.Module) -> dict:
        """PPG's auxiliary phase over the stored rollouts (``self.ppg``), which it then clears: ``ppg_aux_epochs``
        epochs in minibatches the policy phase's size of ``½(V − R)² + ppg_clone_coeff · KL(π_old ‖ π_θ)``, π_old the
        joint action distributions before the phase.  Returns ``ppg/*`` stats over every stored row: value loss and
        explained variance before (``_start``) and after, the final KL, rows and seconds."""
        # pylint: disable=too-many-locals
        cfg = self.config
        began = time.time()
        network.to(self.device)
        network.train()
        if self.aux_optimizer is None:
            self.aux_optimizer = torch.optim.Adam(network.parameters(), lr=cfg.learning_rate, eps=cfg.epsilon)
        obs, masks, returns = self.ppg.batch(self.device)
        rows = returns.shape[0]
        minibatch_size = max(1, -(-rows // (cfg.minibatches * len(self.ppg))))

        def measure():
            """(value loss, explained variance, joint log-probs [rows, 256]) over every stored row."""
            values, joints = [], []
            with torch.no_grad():
                for begin in range(0, rows, minibatch_size):
                    chunk = slice(begin, begin + minibatch_size)
                    mb_obs = {k: v[chunk] for k, v in obs.items()}
                    values.append(network.get_value(mb_obs))
                    joints.append(network.joint_log_probs(mb_obs, masks[chunk]))
            values = torch.cat(values)
            var_y = torch.var(returns)
            explained = float('nan') if var_y == 0 else float(1 - torch.var(returns - values) / var_y)
            return float(0.5 * (values - returns).pow(2).mean()), explained, torch.cat(joints)

        value_loss_start, explained_start, old_joint = measure()
        # All-or-nothing, like optimize: an exception (an interrupt included) restores the weights and aux_optimizer.
        saved_state = {k: v.detach().clone() for k, v in network.state_dict().items()}
        saved_optimizer = copy.deepcopy(self.aux_optimizer.state_dict())
        try:
            for _ in range(cfg.ppg_aux_epochs):
                for mb in torch.randperm(rows, device=self.device).split(minibatch_size):
                    mb_obs = {k: v[mb] for k, v in obs.items()}
                    v_loss = 0.5 * (network.get_value(mb_obs) - returns[mb]).pow(2).mean()
                    kl = joint_kl(old_joint[mb], network.joint_log_probs(mb_obs, masks[mb]))
                    loss = v_loss + cfg.ppg_clone_coeff * kl
                    self.aux_optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(network.parameters(), cfg.max_grad_norm)
                    self.aux_optimizer.step()
        except BaseException:
            network.load_state_dict(saved_state)
            self.aux_optimizer.load_state_dict(saved_optimizer)
            raise

        value_loss, explained, new_joint = measure()
        kl = float(joint_kl(old_joint, new_joint))
        self.ppg.clear()
        return {'ppg/value_loss': value_loss, 'ppg/value_loss_start': value_loss_start, 'ppg/kl': kl,
                'ppg/explained_variance': explained, 'ppg/explained_variance_start': explained_start,
                'ppg/rows': float(rows), 'ppg/seconds': time.time() - began}


def minibatch_forward(network, obs: dict, masks, actions, sequence=None):
    """(``PolicyOutput`` of the minibatch's rows scoring ``actions``, a function giving their joint log-probs).
    ``sequence`` (a recurrent network; ``RolloutBuffer.recompute_sequence``): (``starts`` of the rows, the stored
    states the minibatch's sequences start from): the rows are unrolled as sequences (``LabNet.unroll``) and both
    come from the same heads.  A lab network's rows without memory also run the network once for both
    (``LabNet.evaluate_and_joint``; Perf56, docs/performance.md "Where a lab training's time goes": the teacher term
    ran a second forward and backward of the minibatch; the same values, the gradients summed through one graph
    instead of two; ``TRIFORCE_PPO_SHARED_HEADS=0``: two forwards, as before)."""
    # pylint: disable=import-outside-toplevel,cyclic-import
    from .nets.base import factored_evaluate, factored_joint
    if sequence is None:
        if hasattr(network, 'evaluate_and_joint') and shared_heads():
            return network.evaluate_and_joint(obs, masks, actions)
        return (network.evaluate(obs, masks, actions),
                lambda: network.joint_log_probs(obs, masks))
    heads, _ = network.unroll(obs, sequence[0], sequence[1])
    out = factored_evaluate(heads, masks.bool(), actions)
    out.aux = heads.aux
    return out, lambda: factored_joint(heads, masks.bool())


def shared_heads() -> bool:
    """``TRIFORCE_PPO_SHARED_HEADS`` (default on): a lab network's minibatch runs once (``minibatch_forward``)."""
    from .nets.serve import flag  # pylint: disable=import-outside-toplevel,cyclic-import
    return flag(SHARED_HEADS_ENV, True)


def sync_rollouts() -> bool:
    """``TRIFORCE_PPO_SYNC`` (default off): each rollout starts after the update before it (``SYNC_ENV``)."""
    from .nets.serve import flag  # pylint: disable=import-outside-toplevel,cyclic-import
    return flag(SYNC_ENV, False)


def search_cross_entropy(target: torch.Tensor, joint_log_probs: torch.Tensor) -> torch.Tensor:
    """Mean over rows of CE(π', π_θ) = −Σ_j π'_j log π_θ(j): ``target`` π' ``[B, J]`` (0 off the legal actions),
    ``joint_log_probs`` ``[B, J]`` (``ZeldaPolicy.joint_log_probs``, −inf where illegal; those j are skipped)."""
    return -(target * torch.where(target > 0, joint_log_probs, 0.0)).sum(dim=-1).mean()


def joint_kl(old_log_probs: torch.Tensor, new_log_probs: torch.Tensor,
             weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Mean over rows of KL(π_old ‖ π_θ) = Σ_j π_old(j) (log π_old(j) − log π_θ(j)) over the legal joint actions
    (``ZeldaPolicy.joint_log_probs`` ``[B, J]``, −inf where illegal; both under the same mask); with ``weight``
    (``[B]``) each row's KL is weighted (0: the row has no teacher term), still divided by the rows."""
    legal = torch.isfinite(old_log_probs)
    old = torch.where(legal, old_log_probs, 0.0)
    new = torch.where(legal, new_log_probs, 0.0)
    rows = (old.exp() * (old - new)).sum(dim=-1)
    return (rows if weight is None else rows * weight).mean()


def demo_pick(rows: int, size: int, weights: Optional[torch.Tensor], device) -> Optional[torch.Tensor]:
    """The demonstration rows one minibatch clones: ``size`` rows drawn by ``weights`` (each row's chance,
    ``demos.row_weights``; with replacement, so a group's share holds however few rows it has) when given, else
    ``size`` distinct rows of ``rows`` uniformly (``randperm`` on ``device``, the draw before groups existed) when
    there are more, else None (every row)."""
    if weights is not None:
        return torch.multinomial(weights, size, replacement=True)
    if rows > size:
        return torch.randperm(rows, device=device)[:size]
    return None


def demo_log_prob(network, obs, masks, targets: torch.Tensor) -> torch.Tensor:
    """Log-prob ``[B]`` of demonstration targets; a row whose duration is -1 (``demos.ANY_DURATION``) leaves the
    duration head out (its kind and direction are cloned, the pace is the policy's)."""
    free = targets[:, 2] < 0
    scored = targets.clone()
    scored[free, 2] = 0                 # any index: its head's term is dropped below
    out = network.evaluate(obs, masks, scored)
    lp = out.head_log_prob
    return lp['kind'] + lp['direction'] + torch.where(free, torch.zeros_like(lp['duration']), lp['duration'])


def compute_demo_accuracy(pred_actions: torch.Tensor, target_actions: torch.Tensor) -> float:
    """Exact (kind, direction, duration) accuracy of ``demo_batch`` targets (a duration of -1 matches any); heads that
    don't apply are 0 in both."""
    pred, target = pred_actions.long(), target_actions.long()
    same = pred == target
    same[:, 2] |= target[:, 2] < 0
    return same.all(dim=-1).float().mean().item()

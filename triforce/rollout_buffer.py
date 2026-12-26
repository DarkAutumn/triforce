"""Rollout storage for PPO (port of v1 ``ml_ppo_rollout_buffer``), with dict observations, factored actions,
flat action masks, and frame-aware GAE.  ``ppo.Collector`` fills it from a native ``EnvPool``'s ``rollout``: the
pool's workers act with the Rust copy of the network and write every env's rows in one call.

Layout (``n`` envs, ``T`` steps per env; index ``T`` holds the observation to resume from):

- ``observation[key]``: ``[n, T+1, *shape]`` for every observation key except ``action_mask``
  (integer keys stay int64, the rest float32).
- ``masks``: bool ``[n, T+1, MASK_SIZE]`` (the observation's ``action_mask``).
- ``dones``: ``[n, T+1]``; ``dones[:, t]`` is 1 when the observation at ``t`` starts a new episode.
- ``actions``: int64 ``[n, T, 3]`` (kind, direction, duration).
- ``logp_ent_val``: ``[n, T, 3]``.
- ``rewards``, ``frames``, ``returns``, ``advantages``: ``[n, T]``.  ``reward_abs_max``: the largest absolute step
  reward the envs paid in the rollout (``add_bootstrap`` reads it before it adds the truncations' values).
- With ``search`` (expert iteration, ``ppo.PPOConfig.search``): ``search_mask`` bool ``[n, T]`` (the row was
  searched) and ``search_policy`` ``[n, T, JOINT_SIZE]`` (the search's improved policy π' over the joint actions).
- ``jobs`` and ``steps``: int64 ``[n, T]``, each row's episode ``job`` key and its decision index in that episode
  (0 = the episode's first decision): ``ppo.Collector`` follows episodes across rollouts with them.
- ``health_lost`` float32, ``hits`` int64 and ``blocked`` bool ``[n, T]``: what each decision's action did (hearts
  lost, net; monster hits dealt; a Bubble's touch landed, the sword blocked: round 38), the lab's auxiliary targets
  (``lab.auxiliary``). ``beam_lined`` int64 ``[n, T]``: the directions a sword shot fired from each decision's state
  would meet a monster out of melee range (``zelda::beams::lined_up`` as ``Direction`` bits; round 39's beam head).
- With ``tried = K`` (the lab's ``--try-others``): ``tried_actions`` int64 ``[n, T, K, 3]``, ``tried_lost`` and
  ``tried_blocked`` int64 ``[n, T, K]`` (candidates not taken, tried by the look-ahead: 1 lost health / a Bubble
  touched, 0 not, -1 untried) and ``tried_frames`` int64 ``[n, T]`` (what the trials emulated).
- With ``spoil`` (the spoil aid, a teacher aid: ``docs/spoil-aid.md``; ``EnvPool.rollout(spoil_aid=...)``):
  ``spoil_vetoed`` and ``spoil_judged`` int64 ``[n, T]`` (bits over ``_native.SPOIL_AID_JOINTS``: the swings that
  would spoil a live weapon bomb, the swings judged; 0 where nothing was), ``spoil_replaced`` bool ``[n, T]`` (the
  actor's draw was swapped), ``spoil_frames`` int64 ``[n, T]`` (what the windows emulated) and ``spoil_left``
  float32 ``[n, T]`` (the policy's probability on swings left unjudged, under 0.02 a row).
- With ``hit`` (the hit aid, a teacher aid: docs/rust-actor.md "The hit aid"; ``EnvPool.rollout(hit_aid=...)``):
  ``hit_judged``, ``hit_refused`` and ``hit_wrong`` bool ``[n, T, 352]`` (the joint actions judged, refused, and those
  that left the room by a wrong way), ``hit_clean`` (of a teacher sure of a refused action, the ones its label keeps),
  ``hit_edits`` (the label is one to edit), ``hit_sure``, ``hit_replaced`` bool and ``hit_frames`` int64 ``[n, T]``.
- A recurrent network's sequences (``recompute_sequence``): ``chunk_states`` ``[n, T / L, *state]``, the learner's
  state at the start of every ``L`` decisions (``chunk_length``), for truncated back-propagation through time.
- The lean update's copy (``triforce.lean``): ``card``, what ``upload`` put on the device: ``obs`` (the flat rows of the
  blocks the learner reads, integers in ``lean.NARROW``'s types), ``last`` (index ``T``'s observations), ``masks``,
  ``actions`` and, once ``recompute`` ran with ``keep``, ``aux`` (the auxiliary outputs it kept). ``recompute`` and
  ``flatten`` read it while it is there; ``flatten`` hands it over and drops it.

Frame-aware GAE (design §5.4).  Steps take different numbers of frames, so step ``t`` that lasted ``f_t``
frames uses ``gamma_t = gamma ** (f_t / FRAMES_PER_DISCOUNT)`` and ``lambda_t = lambda ** (f_t /
FRAMES_PER_DISCOUNT)`` with ``FRAMES_PER_DISCOUNT = 8``.  Lambda is scaled the same way so the bias/variance
trade-off spans a fixed amount of game time rather than a fixed number of decisions (a 32-frame MOVE
should not keep 4× more of the trace than four 8-frame ones). Legacy time limits still mask bootstrap.
Opted-in ``bootstrap`` transitions add the discounted final-observation value to the learning reward before
reset (the collector does that); done flags still stop the trace from crossing into the next episode.
"""

from typing import Optional

import numpy as np
import torch
from gymnasium import spaces

from .actions import JOINT_SIZE, MASK_SIZE
from .lean import NARROW, take_rows
from .model import MASK_KEY

FRAMES_PER_DISCOUNT = 8.0


def _storage(shape, integer: bool, n_envs, length, pinned: bool = False):
    return torch.zeros(n_envs, length, *shape, dtype=torch.int64 if integer else torch.float32,
                       pin_memory=pinned and not integer)


def _space_layout(space) -> tuple[tuple, bool]:
    if isinstance(space, spaces.Discrete):
        return (1,), True
    integer = np.issubdtype(space.dtype, np.integer) or isinstance(space, spaces.MultiDiscrete)
    return tuple(space.shape), bool(integer)


def frame_aware_gae(rewards, values, frames, dones_next, last_value, gamma, lam,
                    frames_per_discount=FRAMES_PER_DISCOUNT):
    """Returns (returns, advantages) for trajectory segments ``[..., T]`` (one per leading index, e.g. per env).

    Args:
        rewards, values, frames: ``[..., T]`` tensors for steps 0..T-1.
        dones_next: ``[..., T]`` — 1 when step t ended the episode (terminated or truncated).
        last_value: ``[...]`` value of the observation after step T-1 (ignored if that step ended an episode).
    """
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    return _trace(*_discounted(rewards, values, frames, dones_next, gamma, lam, frames_per_discount), last_value,
                  values)


def _discounted(rewards, values, frames, dones_next, gamma, lam, frames_per_discount=FRAMES_PER_DISCOUNT) -> tuple:
    """``frame_aware_gae``'s inputs in float64: rewards, values, each step's gamma and lambda, 1 - done."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    exponent = torch.as_tensor(frames, dtype=torch.float64) / frames_per_discount
    return (torch.as_tensor(rewards, dtype=torch.float64), torch.as_tensor(values, dtype=torch.float64),
            torch.pow(torch.tensor(gamma, dtype=torch.float64), exponent),
            torch.pow(torch.tensor(lam, dtype=torch.float64), exponent),
            1.0 - torch.as_tensor(dones_next, dtype=torch.float64))


def _trace(rewards, values64, step_gamma, step_lambda, nonterminal, last_value, values):
    """``frame_aware_gae``'s backward loop over ``_discounted``'s tensors: (returns, advantages), float32."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(rewards.shape[:-1], dtype=torch.float64)
    next_value = torch.as_tensor(last_value, dtype=torch.float64).reshape(rewards.shape[:-1])
    for t in reversed(range(rewards.shape[-1])):
        delta = rewards[..., t] + step_gamma[..., t] * next_value * nonterminal[..., t] - values64[..., t]
        last_gae = delta + step_gamma[..., t] * step_lambda[..., t] * nonterminal[..., t] * last_gae
        advantages[..., t] = last_gae
        next_value = values64[..., t]
    advantages = advantages.to(torch.float32)
    return advantages + torch.as_tensor(values).to(torch.float32), advantages


def compute_returns_together(buffers: list['RolloutBuffer'], last_values: list):
    """``RolloutBuffer.compute_returns`` of every buffer in one loop over the steps, the same bits: each buffer's
    discounts are computed apart (a power's last bit can depend on where in a vector it is computed), and the loop adds
    and multiplies env by env. Buffers of different lengths take a loop each."""
    if len({b.memory_length for b in buffers}) > 1:
        for buffer, last in zip(buffers, last_values):
            buffer.compute_returns(last)
        return
    parts = []
    for buffer, last in zip(buffers, last_values):
        buffer.last_values.copy_(torch.as_tensor(last).cpu().reshape(-1))
        parts.append(_discounted(buffer.rewards, buffer.logp_ent_val[:, :, 2], buffer.frames, buffer.dones[:, 1:],
                                 buffer.gamma, buffer.lam))
    returns, advantages = _trace(*(torch.cat(columns) for columns in zip(*parts)),
                                 torch.cat([b.last_values for b in buffers]),
                                 torch.cat([b.logp_ent_val[:, :, 2] for b in buffers]))
    envs = [b.n_envs for b in buffers]
    for buffer, own_returns, own_advantages in zip(buffers, returns.split(envs), advantages.split(envs)):
        buffer.returns.copy_(own_returns)
        buffer.advantages.copy_(own_advantages)


class RolloutBuffer:
    """Env-major rollout storage for ``n_envs`` envs × ``memory_length`` steps."""
    # pylint: disable=too-many-instance-attributes

    def __init__(self, memory_length: int, n_envs: int, observation_space, gamma: float, lam: float,
                 search: bool = False, tried: int = 0, spoil: bool = False, pinned: bool = False, hit: bool = False):
        """``observation_space``: a ``spaces.Dict``, or a pool's ``obs_spec`` (key → ``{'shape', 'dtype'}``).
        ``search``: also keep the search's ``search_mask`` and ``search_policy``; ``tried``: candidates a decision
        of ``EnvPool.rollout(tried=...)``; ``spoil``: keep the spoil aid's verdicts (``spoil_aid=...``), ``hit``: the hit aid's (``hit_aid=...``); ``pinned``:
        what ``upload`` copies lies in page-locked memory (needs the GPU)."""
        # pylint: disable=too-many-arguments, too-many-positional-arguments
        self.memory_length = memory_length
        self.n_envs = n_envs
        self.gamma = gamma
        self.lam = lam
        if isinstance(observation_space, spaces.Dict):
            layout = {key: _space_layout(space) for key, space in observation_space.spaces.items()}
        else:
            layout = {key: (tuple(spec['shape']), bool(np.issubdtype(np.dtype(spec['dtype']), np.integer)))
                      for key, spec in observation_space.items()}
        self.pinned = pinned
        self.observation = {key: _storage(shape, integer, n_envs, memory_length + 1, pinned)
                            for key, (shape, integer) in layout.items() if key != MASK_KEY}
        self._narrow: dict[str, torch.Tensor] = {}      # ``upload``'s narrow copies of the integer blocks
        self.card: Optional[dict] = None
        self.masks = torch.zeros(n_envs, memory_length + 1, MASK_SIZE, dtype=torch.bool, pin_memory=pinned)
        self.dones = torch.zeros(n_envs, memory_length + 1, dtype=torch.float32)
        self.actions = torch.zeros(n_envs, memory_length, 3, dtype=torch.int64, pin_memory=pinned)
        self.logp_ent_val = torch.zeros(n_envs, memory_length, 3, dtype=torch.float32)
        self.rewards = torch.zeros(n_envs, memory_length, dtype=torch.float32)
        self.reward_abs_max = 0.0
        self.frames = torch.zeros(n_envs, memory_length, dtype=torch.float32)
        self.returns = torch.zeros(n_envs, memory_length, dtype=torch.float32)
        self.advantages = torch.zeros(n_envs, memory_length, dtype=torch.float32)
        self.bootstrap_value = torch.zeros(n_envs, memory_length, dtype=torch.float32)
        self.interrupts = torch.zeros(n_envs, memory_length, dtype=torch.int64)
        self.last_values = torch.zeros(n_envs, dtype=torch.float32)
        self.search_mask = torch.zeros(n_envs, memory_length, dtype=torch.bool) if search else None
        self.search_policy = torch.zeros(n_envs, memory_length, JOINT_SIZE, dtype=torch.float32) if search else None
        self.jobs = torch.zeros(n_envs, memory_length, dtype=torch.int64)
        self.steps = torch.zeros(n_envs, memory_length, dtype=torch.int64)
        self.health_lost = torch.zeros(n_envs, memory_length, dtype=torch.float32)
        self.hits = torch.zeros(n_envs, memory_length, dtype=torch.int64)
        self.blocked = torch.zeros(n_envs, memory_length, dtype=torch.bool)
        self.beam_lined = torch.zeros(n_envs, memory_length, dtype=torch.int64)
        # The aimless score's per-decision targets (round 38, zelda::aimless): calm, frames of progress toward the
        # goal, frames added to the calm stretch's waste.
        self.calm = torch.zeros(n_envs, memory_length, dtype=torch.bool)
        self.progress = torch.zeros(n_envs, memory_length, dtype=torch.float32)
        self.waste = torch.zeros(n_envs, memory_length, dtype=torch.float32)
        self.tried = tried
        self.tried_actions = torch.full((n_envs, memory_length, tried, 3), -1, dtype=torch.int64) if tried else None
        self.tried_lost = torch.full((n_envs, memory_length, tried), -1, dtype=torch.int64) if tried else None
        self.tried_blocked = torch.full((n_envs, memory_length, tried), -1, dtype=torch.int64) if tried else None
        self.tried_frames = torch.zeros(n_envs, memory_length, dtype=torch.int64) if tried else None
        self.spoil = spoil
        self.spoil_vetoed = torch.zeros(n_envs, memory_length, dtype=torch.int64) if spoil else None
        self.spoil_judged = torch.zeros(n_envs, memory_length, dtype=torch.int64) if spoil else None
        self.spoil_replaced = torch.zeros(n_envs, memory_length, dtype=torch.bool) if spoil else None
        self.spoil_frames = torch.zeros(n_envs, memory_length, dtype=torch.int64) if spoil else None
        self.spoil_left = torch.zeros(n_envs, memory_length, dtype=torch.float32) if spoil else None
        self.hit = hit
        self.hit_judged = torch.zeros(n_envs, memory_length, JOINT_SIZE, dtype=torch.bool) if hit else None
        self.hit_refused = torch.zeros(n_envs, memory_length, JOINT_SIZE, dtype=torch.bool) if hit else None
        self.hit_wrong = torch.zeros(n_envs, memory_length, JOINT_SIZE, dtype=torch.bool) if hit else None
        self.hit_clean = torch.zeros(n_envs, memory_length, JOINT_SIZE, dtype=torch.bool) if hit else None
        self.hit_sure = torch.zeros(n_envs, memory_length, dtype=torch.bool) if hit else None
        self.hit_edits = torch.zeros(n_envs, memory_length, dtype=torch.bool) if hit else None
        self.hit_replaced = torch.zeros(n_envs, memory_length, dtype=torch.bool) if hit else None
        self.hit_frames = torch.zeros(n_envs, memory_length, dtype=torch.int64) if hit else None
        self.chunk_states: Optional[torch.Tensor] = None
        self.chunk_length = 0

    @property
    def rows(self) -> int:
        """Decisions stored (``n * T``)."""
        return self.n_envs * self.memory_length

    def rollout_buffers(self) -> dict:
        """numpy views of this buffer's memory in the layout ``EnvPool.rollout`` writes: ``obs`` (every key, the
        mask included), ``starts`` (``dones``), ``actions``, ``logp_ent_val``, ``rewards`` (raw step rewards),
        ``frames``, ``bootstrap_value``, ``interrupts``, ``job``, ``step``, and with search ``search_mask`` and
        ``search_policy``."""
        obs = {key: value.numpy() for key, value in self.observation.items()}
        obs[MASK_KEY] = self.masks.numpy()
        views = {'obs': obs, 'starts': self.dones.numpy(), 'actions': self.actions.numpy(),
                 'logp_ent_val': self.logp_ent_val.numpy(), 'rewards': self.rewards.numpy(),
                 'frames': self.frames.numpy(), 'bootstrap_value': self.bootstrap_value.numpy(),
                 'interrupts': self.interrupts.numpy(), 'job': self.jobs.numpy(), 'step': self.steps.numpy(),
                 'health_lost': self.health_lost.numpy(), 'hits': self.hits.numpy(), 'blocked': self.blocked.numpy(),
                 'beam_lined': self.beam_lined.numpy(),
                 'calm': self.calm.numpy(), 'progress': self.progress.numpy(), 'waste': self.waste.numpy()}
        if self.tried:
            views.update(tried_actions=self.tried_actions.numpy(), tried_lost=self.tried_lost.numpy(),
                         tried_blocked=self.tried_blocked.numpy(), tried_frames=self.tried_frames.numpy())
        if self.spoil:
            views.update(spoil_vetoed=self.spoil_vetoed.numpy(), spoil_judged=self.spoil_judged.numpy(),
                         spoil_replaced=self.spoil_replaced.numpy(), spoil_frames=self.spoil_frames.numpy(),
                         spoil_left=self.spoil_left.numpy())
        if self.hit:
            views.update(hit_judged=self.hit_judged.numpy(), hit_refused=self.hit_refused.numpy(),
                         hit_wrong=self.hit_wrong.numpy(), hit_edits=self.hit_edits.numpy(),
                         hit_clean=self.hit_clean.numpy(), hit_sure=self.hit_sure.numpy(),
                         hit_replaced=self.hit_replaced.numpy(),
                         hit_frames=self.hit_frames.numpy())
        if self.search_mask is not None:
            views['search_mask'] = self.search_mask.numpy()
            views['search_policy'] = self.search_policy.numpy()
        return views

    def upload(self, device, reads):
        """Copies the blocks ``reads`` names, the masks and the actions to ``device`` once, as ``card`` (the module
        docstring)."""
        length, card = self.memory_length, {}
        for key in sorted(reads):
            value = self.observation[key]
            if key in NARROW:
                if key not in self._narrow:
                    self._narrow[key] = torch.from_numpy(np.zeros(value.shape, NARROW[key]))
                    if self.pinned:
                        self._narrow[key] = self._narrow[key].pin_memory()
                # numpy's cast: one thread. Torch's would wake its OpenMP helpers on the cores the games play on.
                np.copyto(self._narrow[key].numpy(), value.numpy(), casting='unsafe')
                value = self._narrow[key]
            card[key] = value.to(device, non_blocking=True)
        self.card = {'obs': {k: v[:, :length].reshape(-1, *v.shape[2:]) for k, v in card.items()},
                     'last': {k: v[:, length].clone() for k, v in card.items()},
                     'masks': self.masks.to(device, non_blocking=True)[:, :length].reshape(-1, MASK_SIZE),
                     'actions': self.actions.to(device, non_blocking=True).reshape(-1, 3)}

    @torch.no_grad()
    def recompute(self, network, device, chunk: int = 4096, keep: tuple = ()):
        """Replaces the actors' log-prob, entropy and value with ``network``'s (torch) over every stored step, and
        returns the values ``[n]`` of the observations at index ``T``: the update then compares torch with torch,
        never with the Rust actor's numerics.  Rollouts run one update behind the learner (``ppo.PPO.train``); the
        log-prob is the learner's current policy's, not the acting one's (measured: with the acting policy's, the
        KL early stop spends its budget on that lag and learning halves).  The network is moved to ``device`` first,
        so the forward runs there. After ``upload`` it reads ``card``; ``keep`` then names auxiliary outputs of this
        pass to keep there (``lab.auxiliary.held_out`` reads them)."""
        network.to(device)
        network.eval()
        length = self.memory_length
        if self.card is None:
            obs = {key: value[:, :length].reshape(-1, *value.shape[2:]) for key, value in self.observation.items()}
            masks = self.masks[:, :length].reshape(-1, MASK_SIZE)
            actions = self.actions.reshape(-1, 3)
            last = {key: value[:, length] for key, value in self.observation.items()}
        else:
            obs, masks, actions, last = (self.card[k] for k in ('obs', 'masks', 'actions', 'last'))
        kept: dict = {name: [] for name in keep}
        out = torch.empty(actions.shape[0], 3)
        for begin in range(0, actions.shape[0], chunk):
            rows = slice(begin, begin + chunk)
            result = network.evaluate({k: v.to(device) for k, v in take_rows(obs, rows).items()},
                                      masks[rows].to(device), actions[rows].to(device))
            out[rows] = torch.stack([result.log_prob, result.entropy, result.value], dim=-1).cpu()
            for name, parts in kept.items():
                parts.append(result.aux[name])
        self.logp_ent_val.copy_(out.view(self.n_envs, length, 3))
        if kept:
            self.card['aux'] = {name: torch.cat(parts) for name, parts in kept.items()}
        return network.get_value({k: v.to(device) for k, v in take_rows(last, slice(None)).items()}).cpu()

    @torch.no_grad()
    def recompute_sequence(self, network, device, state, chunk_length: int):
        """``recompute`` for a recurrent network (``LabNet.recurrent``): runs it over the rollout in order, every
        env at once, from ``state`` (``[n, ...]``, the state the last rollout ended with; None: the initial one),
        the state starting over where a row starts an episode; keeps the state at the start of every
        ``chunk_length`` decisions (``chunk_states``). Returns (the values of the observations at index ``T``, the
        state after the last decision: the next rollout's ``state``)."""
        # pylint: disable=too-many-locals
        from .nets.base import factored_evaluate  # pylint: disable=import-outside-toplevel,cyclic-import
        length = self.memory_length
        if length % chunk_length:
            raise ValueError(f"steps per env ({length}) must be a multiple of the sequence length ({chunk_length})")
        network.to(device)
        network.eval()
        fresh = network.initial_state(self.n_envs).to(device)
        state = fresh.clone() if state is None else state.to(device)
        starts = self.dones.to(device).bool()
        shape = (-1, *([1] * (state.dim() - 1)))
        chunks, out = [], torch.empty(self.n_envs, length, 3, device=device)
        for t in range(length + 1):
            obs = network._batch({k: v[:, t].to(device) for k, v in self.observation.items()})  # pylint: disable=protected-access
            if t == length:
                carry = state
                state = torch.where(starts[:, t].view(shape), fresh, state)
                last = network.heads(obs, state)[0].value
                break
            state = torch.where(starts[:, t].view(shape), fresh, state)
            if t % chunk_length == 0:
                chunks.append(state)
            heads, state = network.heads(obs, state)
            result = factored_evaluate(heads, self.masks[:, t].to(device), self.actions[:, t].to(device))
            out[:, t] = torch.stack([result.log_prob, result.entropy, result.value], dim=-1)
        self.logp_ent_val.copy_(out.cpu())
        self.chunk_states = torch.stack(chunks, dim=1).cpu()
        self.chunk_length = chunk_length
        return last.cpu(), carry

    def add_bootstrap(self):
        """Adds each bootstrapped truncation's discounted final-observation value to its step's reward (design
        §5.4: the trace stops at the done flag, the value of where the episode was cut off doesn't).  First it keeps
        the largest absolute reward the envs paid a step (``reward_abs_max``, the trainer's
        ``charts/reward_abs_max``): an unbounded reward term shows there the iteration it appears."""
        self.reward_abs_max = float(self.rewards.abs().max())
        discount = torch.pow(torch.tensor(self.gamma), self.frames / FRAMES_PER_DISCOUNT)
        self.rewards.add_(discount * self.bootstrap_value)

    def compute_returns(self, last_values):
        """Frame-aware GAE per env; ``last_values[i]`` is the value of env ``i``'s observation at index ``T``."""
        self.last_values.copy_(torch.as_tensor(last_values).cpu().reshape(-1))
        returns, advantages = frame_aware_gae(self.rewards, self.logp_ent_val[:, :, 2], self.frames,
                                              self.dones[:, 1:], self.last_values, self.gamma, self.lam)
        self.returns.copy_(returns)
        self.advantages.copy_(advantages)

    def monte_carlo_returns(self):
        """(returns, returns − values) ``[n, T]`` with λ = 1: discounted to the episode's end, bootstrapped like
        ``compute_returns`` (same values, the last values it was given, frame-aware discount)."""
        return frame_aware_gae(self.rewards, self.logp_ent_val[:, :, 2], self.frames, self.dones[:, 1:],
                               self.last_values, self.gamma, 1.0)

    def flatten(self, device) -> dict:
        """Batch tensors [n·T, ...] for optimization (``search_mask``/``search_policy`` only with search); after
        ``upload`` the observations, masks and actions (and ``held_aux``, the auxiliary outputs kept) are ``card``'s."""
        length = self.memory_length
        card, self.card = self.card, None
        if card is None:
            batch = {'obs': {key: value[:, :length].reshape(-1, *value.shape[2:]).to(device)
                             for key, value in self.observation.items()}}
            batch['masks'] = self.masks[:, :length].reshape(-1, MASK_SIZE).to(device)
            batch['actions'] = self.actions.reshape(-1, 3).to(device)
        else:
            batch = {'obs': card['obs'], 'masks': card['masks'], 'actions': card['actions']}
            if 'aux' in card:
                batch['held_aux'] = card['aux']
        batch['logprobs'] = self.logp_ent_val[:, :, 0].reshape(-1).to(device)
        batch['values'] = self.logp_ent_val[:, :, 2].reshape(-1).to(device)
        batch['advantages'] = self.advantages.reshape(-1).to(device)
        batch['returns'] = self.returns.reshape(-1).to(device)
        if self.search_mask is not None:
            batch['search_mask'] = self.search_mask.reshape(-1).to(device)
            batch['search_policy'] = self.search_policy.reshape(-1, JOINT_SIZE).to(device)
        batch['frames'] = self.frames.reshape(-1).to(device)
        batch['health_lost'] = self.health_lost.reshape(-1).to(device)
        batch['hits'] = self.hits.reshape(-1).to(device)
        batch['blocked'] = self.blocked.reshape(-1).to(device)
        batch['beam_lined'] = self.beam_lined.reshape(-1).to(device)
        batch['calm'] = self.calm.reshape(-1).to(device)
        batch['progress'] = self.progress.reshape(-1).to(device)
        batch['waste'] = self.waste.reshape(-1).to(device)
        if self.tried:
            batch['tried_actions'] = self.tried_actions.reshape(-1, self.tried, 3).to(device)
            batch['tried_lost'] = self.tried_lost.reshape(-1, self.tried).to(device)
            batch['tried_blocked'] = self.tried_blocked.reshape(-1, self.tried).to(device)
        if self.spoil:
            batch['spoil_vetoed'] = self.spoil_vetoed.reshape(-1).to(device)
            batch['spoil_judged'] = self.spoil_judged.reshape(-1).to(device)
            batch['spoil_replaced'] = self.spoil_replaced.reshape(-1).to(device)
            batch['spoil_frames'] = self.spoil_frames.reshape(-1).to(device)
            batch['spoil_left'] = self.spoil_left.reshape(-1).to(device)
        if self.hit:
            for name in ('hit_judged', 'hit_refused', 'hit_wrong', 'hit_clean'):
                batch[name] = getattr(self, name).reshape(-1, JOINT_SIZE).to(device)
            batch['hit_sure'] = self.hit_sure.reshape(-1).to(device)
            batch['hit_edits'] = self.hit_edits.reshape(-1).to(device)
            batch['hit_replaced'] = self.hit_replaced.reshape(-1).to(device)
            batch['hit_frames'] = self.hit_frames.reshape(-1).to(device)
            batch['job'] = self.jobs.reshape(-1).to(device)
        if self.chunk_states is not None:
            batch['chunk_states'] = self.chunk_states.reshape(-1, *self.chunk_states.shape[2:]).to(device)
            batch['starts'] = self.dones[:, :length].reshape(-1).bool().to(device)
        return batch

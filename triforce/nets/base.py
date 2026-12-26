"""The interface every lab network implements (docs/lab.md "Adding a network").

A network computes, for a batch of observations, the raw logits of the factored action heads and a value:

- ``kind`` ``[B, K]``: the kind head;
- ``direction`` ``[B, K, D]``: row ``k`` is the direction head given kind ``k``;
- ``duration`` ``[B, K, U]``: row ``k`` is the duration head given kind ``k``;
- ``value`` ``[B]``; ``aux``: any auxiliary outputs (a hit predictor, ...), for the network's own losses.

Masks, the forced-kind rule (one legal kind: the kind head contributes nothing), heads that don't apply (a kind's
row all masked), sampling, act modes and log-probs are not the network's business: ``factored_evaluate`` and
``factored_joint`` (torch, for the learner) and ``policy::logits::Heads::act`` (Rust, for acting in the pool)
compute them from the logits exactly as ``ZeldaPolicy`` does from its own.

A network with memory returns a new state beside its heads; the server keeps it per env (``serve.Server``).
"""

from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Optional

import torch
from torch import nn

from ..actions import NUM_DIRECTIONS, NUM_DURATIONS, NUM_KINDS
from ..lean import GRID_ROW, GRID_TABLE
from ..model import MASK_KEY, WAND_KEY, PolicyOutput, ZeldaPolicy, _masked_head, split_noise


@dataclass
class Heads:
    """One batch's head logits and value (the module docstring)."""
    kind: torch.Tensor
    direction: torch.Tensor
    duration: torch.Tensor
    value: torch.Tensor
    aux: dict = field(default_factory=dict)

    def flat(self) -> torch.Tensor:
        """``[B, K * (1 + D + U)]``: the action mask's layout (``ExternalQueue.answer``, ``policy::logits``)."""
        batch = self.kind.shape[0]
        return torch.cat([self.kind, self.direction.reshape(batch, -1), self.duration.reshape(batch, -1)], dim=-1)


def split_mask(mask: torch.Tensor):
    """(kind ``[B, K]``, direction ``[B, K, D]``, duration ``[B, K, U]``) parts of a flat action mask."""
    batch = mask.shape[0]
    kind = mask[:, :NUM_KINDS]
    directions = mask[:, NUM_KINDS:NUM_KINDS + NUM_KINDS * NUM_DIRECTIONS].view(batch, NUM_KINDS, NUM_DIRECTIONS)
    durations = mask[:, NUM_KINDS + NUM_KINDS * NUM_DIRECTIONS:].view(batch, NUM_KINDS, NUM_DURATIONS)
    return kind, directions, durations


def factored_evaluate(heads: Heads, mask: torch.Tensor, actions=None, deterministic: bool = False,
                      noise=None) -> PolicyOutput:
    """``ZeldaPolicy.evaluate`` on given logits: samples (or scores ``actions``) under ``mask``."""
    # pylint: disable=too-many-locals
    batch = heads.kind.shape[0]
    rows = torch.arange(batch, device=mask.device)
    kind_mask, dir_masks, dur_masks = split_mask(mask)
    if noise is None and not kind_mask.any(dim=-1).all():
        bad = int((~kind_mask.any(dim=-1)).nonzero()[0, 0])
        raise ValueError(f"Empty kind mask in batch element {bad}: {mask[bad].tolist()}")
    kind_noise = dir_noise = dur_noise = None
    if noise is not None:
        kind_noise, dir_noise, dur_noise = split_noise(torch.as_tensor(noise, device=mask.device))
    if actions is not None:
        actions = torch.as_tensor(actions, device=mask.device).long().view(batch, 3)
    kind_lp, kind_ent, kind = _masked_head(heads.kind, kind_mask, None if actions is None else actions[:, 0],
                                           deterministic, kind_noise)
    dir_lp, dir_ent, direction, dir_applies = ZeldaPolicy._sub_head(  # pylint: disable=protected-access
        heads.direction[rows, kind], dir_masks[rows, kind], None if actions is None else actions[:, 1],
        deterministic, dir_noise)
    dur_lp, dur_ent, duration, dur_applies = ZeldaPolicy._sub_head(  # pylint: disable=protected-access
        heads.duration[rows, kind], dur_masks[rows, kind], None if actions is None else actions[:, 2],
        deterministic, dur_noise)
    kind_applies = kind_mask.sum(dim=-1) > 1
    kind_lp = torch.where(kind_applies, kind_lp, 0.0)
    kind_ent = torch.where(kind_applies, kind_ent, 0.0)
    if actions is None:
        actions = torch.stack([kind, direction, duration], dim=-1)
    return PolicyOutput(actions=actions, log_prob=kind_lp + dir_lp + dur_lp, entropy=kind_ent + dir_ent + dur_ent,
                        value=heads.value,
                        head_entropy={'kind': kind_ent, 'direction': dir_ent, 'duration': dur_ent},
                        head_applies={'kind': kind_applies, 'direction': dir_applies, 'duration': dur_applies},
                        head_log_prob={'kind': kind_lp, 'direction': dir_lp, 'duration': dur_lp})


def factored_joint(heads: Heads, mask: torch.Tensor) -> torch.Tensor:
    """``ZeldaPolicy.joint_log_probs`` on given logits: ``[B, K * D * U]``, ``-inf`` where illegal."""
    batch = heads.kind.shape[0]
    kind_mask, dir_masks, dur_masks = split_mask(mask)
    kind_lp = torch.log_softmax(heads.kind.masked_fill(~kind_mask, -1e9), dim=-1)
    kind_lp = torch.where((kind_mask.sum(dim=-1) > 1).unsqueeze(-1), kind_lp, 0.0)
    dir_lp, dir_legal = ZeldaPolicy._joint_sub_head(heads.direction, dir_masks)  # pylint: disable=protected-access
    dur_lp, dur_legal = ZeldaPolicy._joint_sub_head(heads.duration, dur_masks)  # pylint: disable=protected-access
    joint = (kind_lp[:, :, None, None] + dir_lp[:, :, :, None]) + dur_lp[:, :, None, :]
    legal = kind_mask[:, :, None, None] & dir_legal[:, :, :, None] & dur_legal[:, :, None, :]
    return joint.masked_fill(~legal, float('-inf')).reshape(batch, -1)


class NetConfig(dict):
    """A lab network's ``model_config``: its ``arch``, its ``obs_spec`` and its own settings (plain data)."""

    @property
    def obs_spec(self) -> dict:
        return self['obs_spec']

    def to_dict(self) -> dict:
        return dict(self)


class LabNet(nn.Module):
    """Base of every lab network: subclasses set ``arch`` and ``defaults``, build their layers in ``__init__``
    (call ``super().__init__(config)`` first: ``self.config`` then holds the defaults with the given settings over
    them) and implement ``heads``.  The rest (what the learner, the evaluations and the chains call) is here.
    ``lean``: the highest level of the lean update (``triforce.lean``) proven for the class; from 2 on its ``heads``
    reads ``lean.GRID_TABLE`` and ``lean.GRID_ROW`` where they stand in for the grids."""
    arch: ClassVar[str] = ''
    defaults: ClassVar[dict] = {}
    lean: ClassVar[int] = 0
    # Settings only some networks of the arch have (the subclass says which): a config without them stays without.
    optional: ClassVar[frozenset] = frozenset()

    def __init__(self, config: dict):
        super().__init__()
        config = dict(config)
        if config.get('arch', self.arch) != self.arch:
            raise ValueError(f"model_config arch {config['arch']!r} given to {type(self).__name__} ({self.arch!r})")
        unknown = set(config) - set(self.defaults) - self.optional - {'arch', 'obs_spec'}
        if unknown:
            raise ValueError(f"Unknown {self.arch} config keys: {sorted(unknown)}")
        if not config.get('obs_spec'):
            raise ValueError(f"{self.arch} needs a config with obs_spec")
        self.config = NetConfig({**self.defaults, **config, 'arch': self.arch})

    # ------------------------------------------------------------------ what a network implements

    def heads(self, obs: dict, state: Any = None) -> tuple[Heads, Any]:
        """(``Heads`` of the batch ``obs`` (key -> tensor ``[B, ...]`` on this module's device), the new state).
        ``state``: None for a network without memory; else a tensor ``[B, ...]`` from ``initial_state`` or the last
        call, row for row."""
        raise NotImplementedError

    def initial_state(self, batch: int) -> Optional[torch.Tensor]:  # pylint: disable=unused-argument
        """A fresh episode's state ``[batch, ...]`` (None: no memory)."""
        return None

    # ------------------------------------------------------------------ derived (the learner's interface)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _batch(self, obs) -> dict:
        """Numpy/tensor observations as batched tensors on this module's device (keys outside ``obs_spec`` are
        dropped, except the action mask); ``ZeldaPolicy._batch``."""
        device, result = self.device, {}
        for key, value in obs.items():
            if key in (GRID_TABLE, GRID_ROW):       # the learner's own, on its device (``triforce.lean``)
                result[key] = value
                continue
            spec = self.config.obs_spec.get(key)
            if spec is None and key != MASK_KEY:
                continue
            tensor = torch.as_tensor(value, device=device)
            if spec is not None and tensor.dim() == len(spec['shape']):
                tensor = tensor.unsqueeze(0)
            result[key] = tensor
        return result

    def _mask(self, obs: dict, mask) -> torch.Tensor:
        mask = torch.as_tensor(obs[MASK_KEY] if mask is None else mask, device=self.device).bool()
        return mask.unsqueeze(0) if mask.dim() == 1 else mask

    def _heads(self, obs: dict) -> Heads:
        """The heads of a batch of independent rows (a recurrent network from its initial state)."""
        batch = next(v for k, v in obs.items() if k != GRID_TABLE).shape[0]
        state = self.initial_state(batch)
        return self.heads(obs, None if state is None else state.to(self.device))[0]

    @property
    def recurrent(self) -> bool:
        """Whether the network has memory (``initial_state`` gives a state): the learner then trains it on
        sequences (``unroll``; ``ppo`` "recurrent networks")."""
        return self.initial_state(1) is not None

    def unroll(self, obs: dict, starts: torch.Tensor, state: torch.Tensor) -> tuple[Heads, torch.Tensor]:
        """The heads of ``C`` sequences of ``L`` decisions, row ``c * L + t`` the ``t``-th of sequence ``c``
        (``obs``: key -> ``[C * L, ...]``; ``starts`` ``[C * L]`` bool: the row starts an episode, its state is the
        initial one), each sequence from ``state[c]`` (``[C, ...]``). Returns (the heads of every row, the state
        after the last row). Truncated back-propagation through time: the gradient flows within a sequence and
        stops at its stored start state."""
        obs = self._batch(obs)
        count = state.shape[0]
        length = starts.shape[0] // count
        steps = {k: v.view(count, length, *v.shape[1:]) for k, v in obs.items()}
        starts = starts.view(count, length).to(state.device)
        fresh = self.initial_state(count).to(state.device)
        parts = []
        for t in range(length):
            keep = (~starts[:, t]).view(-1, *([1] * (state.dim() - 1)))
            state = torch.where(keep, state, fresh)
            heads, state = self.heads({k: v[:, t] for k, v in steps.items()}, state)
            parts.append(heads)

        def joined(values: list) -> torch.Tensor:    # [C, L, ...] -> [C * L, ...] in row order
            stacked = torch.stack(values, dim=1)
            return stacked.reshape(count * length, *stacked.shape[2:])

        return Heads(joined([h.kind for h in parts]), joined([h.direction for h in parts]),
                     joined([h.duration for h in parts]), joined([h.value for h in parts]),
                     {k: joined([h.aux[k] for h in parts]) for k in parts[0].aux}), state

    def evaluate(self, obs, mask=None, actions=None, deterministic=False, noise=None) -> PolicyOutput:
        """``ZeldaPolicy.evaluate`` (a recurrent network's rows from its initial state: ``_heads``); the output's
        ``aux`` holds the heads' auxiliary outputs."""
        obs = self._batch(obs)
        heads = self._heads(obs)
        out = factored_evaluate(heads, self._mask(obs, mask), actions, deterministic, noise)
        out.aux = heads.aux
        return out

    def joint_log_probs(self, obs, mask=None) -> torch.Tensor:
        obs = self._batch(obs)
        return factored_joint(self._heads(obs), self._mask(obs, mask))

    def get_value(self, obs) -> torch.Tensor:
        return self._heads(self._batch(obs)).value

    def evaluate_and_joint(self, obs, mask=None, actions=None) -> tuple[PolicyOutput, Callable[[], torch.Tensor]]:
        """``evaluate``'s output and a function giving ``joint_log_probs`` of the same rows, from one forward (a
        learner's minibatch scored and KL'd against its teacher: Perf56, docs/performance.md "Where a lab training's
        time goes"). A network that overrides ``evaluate`` and ``joint_log_probs`` overrides this too."""
        obs = self._batch(obs)
        heads = self._heads(obs)
        mask = self._mask(obs, mask)
        out = factored_evaluate(heads, mask, actions)
        out.aux = heads.aux
        return out, lambda: factored_joint(heads, mask)

    def joint_and_value(self, obs, mask=None) -> tuple[torch.Tensor, torch.Tensor]:
        """``joint_log_probs`` and ``get_value`` of the same rows from one forward (a teacher's labels)."""
        obs = self._batch(obs)
        heads = self._heads(obs)
        return factored_joint(heads, self._mask(obs, mask)), heads.value

    def get_action(self, obs, mask=None, deterministic=False) -> torch.Tensor:
        return self.evaluate(obs, mask, deterministic=deterministic).actions

    def head_entropies(self, obs, mask=None, actions=None) -> dict[str, float]:
        return ZeldaPolicy.head_entropies(self, obs, mask, actions)  # type: ignore[arg-type]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def to_native(self, wand: Optional[bool] = None):
        """The network as a pool policy: an ``_native.ExternalPolicy`` served from this process (``serve``), on a
        frozen copy of the current weights (the learner may change these meanwhile).  ``wand``: the pool it will play
        in has the wand's observation keys (``EnvPool.wand``); None: it does exactly when the network reads them, so
        only a chain, where a network that doesn't may play beside one that does, has to say."""
        from .serve import default_server  # pylint: disable=import-outside-toplevel
        return default_server(WAND_KEY in self.config.obs_spec if wand is None else wand).serve_copy(self)

"""The v2 policy network (design §7.3): structured observations in, factored timed-option actions out.

No vision.  Every observation block (built natively; ``observation.observation_space()``) gets its own small encoder:

- ``room_id`` → ``nn.Embedding`` (dim ~16).
- ``entity_types`` + ``entity_features`` → type embedding, projection, 1–2 layer transformer encoder over the
  slots with a padding mask built from the presence feature (``entity_features[..., 0]``), mean-pooled over
  present slots.  An all-empty row unmasks slot 0 so attention never sees an all ``-inf`` row.
- ``grid`` → tile-class embedding, then a small conv stack and a linear layer.
- Every other float block (``room_state``, ``link``, ``history``, ``objective``) is concatenated as is.

The concatenated features feed separate policy and value MLP towers (v1 ``MlpExtractor``).  Action heads are
factored: kind (K) → direction (8) and duration (4), where the direction/duration heads are conditioned on the
kind (a per-kind embedding is added to a projection of the policy features).

Masking follows ``actions.ActionMask.to_flat()``: the kind mask comes from ``mask[:K]``; the direction and
duration masks are the rows of the sampled (or given) kind.  A head whose row is all False for that kind
does not apply: its log-prob and entropy are 0 and its sampled index is 0 (matching ``Action.to_indices``).
When only one kind is legal, the kind head is excluded from log-prob and entropy (v1's forced-type rule).

Sampling uses ``torch.multinomial`` (the global torch RNG) unless the caller passes Gumbel ``noise`` (one row of
``NOISE_SIZE`` values per sample, e.g. ``_native.keyed_noise``): then each head picks ``argmax(log_probs + noise)``,
so a row's choice depends only on its own inputs and noise.  The agent itself acts with the Rust copy of this
network (``to_native``, ``crates/policy``); torch is the learner.
"""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields
from typing import Optional

import numpy as np
import torch
from torch import nn
from gymnasium import spaces

from .actions import MASK_SIZE, NUM_DIRECTIONS, NUM_DURATIONS, NUM_KINDS

# Full 32-bit math on the card, never TF32 (the owner, Dec 26; docs/performance.md "Full precision"). PyTorch lets cuDNN
# take it for convolutions unless told not to. Here because every process that builds or loads a network imports this
# module first, before a CUDA graph can be captured.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def math_switches() -> dict:
    """Whether the card may round to TF32 in this process, as its manifest records it."""
    return {'convolution_tf32': torch.backends.cudnn.allow_tf32, 'matmul_tf32': torch.backends.cuda.matmul.allow_tf32}


MASKED_LOGIT = -1e9

# Gumbel noise columns per sample: the first LEAD_KINDS kinds, the direction head, the duration head, then the later
# kinds (crates/policy `Pick::Sample`): adding kinds moves no column, so a model widened by ``convert.py`` samples
# exactly as before while its new kinds are masked.
NOISE_SIZE = NUM_KINDS + NUM_DIRECTIONS + NUM_DURATIONS
LEAD_KINDS = 8


def split_noise(noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(kind, direction, duration) columns of ``[B, NOISE_SIZE]`` noise (the layout above)."""
    lead = min(NUM_KINDS, LEAD_KINDS)
    rest = lead + NUM_DIRECTIONS + NUM_DURATIONS
    kind = torch.cat([noise[..., :lead], noise[..., rest:]], dim=-1)
    return kind, noise[..., lead:lead + NUM_DIRECTIONS], noise[..., lead + NUM_DIRECTIONS:rest]


# Observation keys with special encoders; every other non-mask key is a float vector concatenated directly.
ROOM_KEY = 'room_id'
ENTITY_TYPES_KEY = 'entity_types'
ENTITY_FEATURES_KEY = 'entity_features'
GRID_KEY = 'grid'
MASK_KEY = 'action_mask'
# Schema 7's per-entity token blocks (round36.md "Observation v7 and the hit network"), schema 8's (round40.md
# "Observation v7's danger block"), schema 9's (round40.md "The chase target": ``entity_chase`` per entity, ``chase``
# beside Link's own block), schema 10's (round40.md "The Goriya teacher": ``entity_shooter`` per entity) and schema
# 11's (docs/observation-2.0.2.0.md: ``entity_wizzrobe`` per entity): read by the token networks (``nets/hitnet.py``),
# never by ``ZeldaPolicy`` (nor the Rust actor), whose layout leaves them out.
ENTITY_REL_KEY = 'entity_rel'
ENTITY_CONTACT_KEY = 'entity_contact'
ENTITY_THREAT_KEY = 'entity_threat'
CHASE_KEY = 'chase'
ENTITY_CHASE_KEY = 'entity_chase'
ENTITY_SHOOTER_KEY = 'entity_shooter'
ENTITY_WIZZROBE_KEY = 'entity_wizzrobe'
# Schema 15's two (``env::wand_obs``): only in the observations of a 100% task that offers the magic wand
# (``items: {wand: true}``), and in the layout of a network trained on one.
WAND_KEY = 'wand'
ENTITY_WAND_KEY = 'entity_wand'
TOKEN_KEYS = (ENTITY_REL_KEY, ENTITY_CONTACT_KEY, ENTITY_THREAT_KEY, CHASE_KEY, ENTITY_CHASE_KEY, ENTITY_SHOOTER_KEY,
              ENTITY_WIZZROBE_KEY, WAND_KEY, ENTITY_WAND_KEY)
_SPECIAL_KEYS = (ROOM_KEY, ENTITY_TYPES_KEY, ENTITY_FEATURES_KEY, GRID_KEY, MASK_KEY) + TOKEN_KEYS


def policy_spec(obs_spec: dict) -> dict:
    """``obs_spec`` without the keys a ``ZeldaPolicy`` never reads (``TOKEN_KEYS``): its layout, so a network built
    on schema 7 has the same ``obs_spec`` (and plays the same in Rust) as one built on schema 6."""
    return {k: v for k, v in obs_spec.items() if k not in TOKEN_KEYS}


@dataclass
class ModelConfig:
    """Network hyperparameters plus the observation layout the network was built for.

    ``obs_spec`` maps each observation key to ``{'shape': [...], 'vocab': int | None}`` and is filled from the
    observation space, so a checkpoint's ``model_config`` is enough to rebuild the network.
    """
    room_embed_dim: int = 16
    entity_embed_dim: int = 16
    entity_d_model: int = 64
    entity_heads: int = 4
    entity_layers: int = 1
    entity_ff_dim: int = 128
    entity_out_dim: int = 64
    tile_embed_dim: int = 4
    grid_channels: tuple = (16, 32, 32)
    grid_out_dim: int = 128
    hidden_dim: int = 256
    # Layers of each tower (MlpExtractor); a checkpoint without it has 3, and 3 isn't written (older code reads it).
    tower_depth: int = 3
    obs_spec: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Plain-data form for checkpoints."""
        result = asdict(self)
        result['grid_channels'] = list(self.grid_channels)
        if self.tower_depth == 3:
            del result['tower_depth']
        return result

    @staticmethod
    def from_dict(data: Optional[dict]) -> 'ModelConfig':
        """Inverse of to_dict.  Unknown keys raise so typos in configs are caught.  Checkpoints saved before r56
        (commit 3f48268) carry ``grid_encoder: 'conv'``: the conv encoder is the only one left, so that key is
        accepted and dropped; any other encoder raises."""
        data = dict(data or {})
        encoder = data.pop('grid_encoder', 'conv')
        if encoder != 'conv':
            raise ValueError(f"model_config grid_encoder {encoder!r} is not supported (only 'conv' remains)")
        known = {f.name for f in fields(ModelConfig)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown model config keys: {sorted(unknown)}")
        if 'grid_channels' in data:
            data['grid_channels'] = tuple(data['grid_channels'])
        return ModelConfig(**data)


def _space_vocab(space) -> Optional[int]:
    """Embedding vocabulary size for an integer space, or None for float spaces."""
    if isinstance(space, spaces.MultiDiscrete):
        return int(np.max(space.nvec))
    if isinstance(space, spaces.Discrete):
        return int(space.n)
    if isinstance(space, spaces.Box) and np.issubdtype(space.dtype, np.integer):
        return int(np.max(space.high)) + 1
    return None


def obs_spec_from_space(observation_space: spaces.Dict) -> dict:
    """Shapes and vocab sizes of every observation key (see ModelConfig.obs_spec)."""
    spec = {}
    for key, space in observation_space.spaces.items():
        shape = list(space.shape) if space.shape is not None else []
        if isinstance(space, spaces.Discrete):
            shape = [1]
        spec[key] = {'shape': shape, 'vocab': _space_vocab(space)}
    for key in (ROOM_KEY, ENTITY_TYPES_KEY, GRID_KEY):
        if key not in spec or spec[key]['vocab'] is None:
            raise ValueError(f"Observation space needs an integer '{key}' block")
    if ENTITY_FEATURES_KEY not in spec:
        raise ValueError(f"Observation space needs '{ENTITY_FEATURES_KEY}'")
    return spec


_OVERWRITTEN: ContextVar[bool] = ContextVar('weights_overwritten', default=False)


@contextmanager
def weights_overwritten():
    """For building a network whose every weight a checkpoint then replaces: ``layer_init`` draws its random numbers
    but doesn't orthogonalize them (a QR on every core, which on a busy machine took most of a served network's 2 to
    49 seconds of loading, Dec 25). Torch's generator ends where it did, so what is drawn after a load is the same."""
    token = _OVERWRITTEN.set(True)
    try:
        yield
    finally:
        _OVERWRITTEN.reset(token)


def layer_init(layer: nn.Module, std: float = float(np.sqrt(2)), bias_const: float = 0.0) -> nn.Module:
    """Orthogonal init (v1 Network.layer_init)."""
    if _OVERWRITTEN.get():
        torch.nn.init.normal_(layer.weight)
    else:
        torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def _masked_head(logits, mask, given, deterministic, noise=None):
    """(log_prob [B], entropy [B], choice [B]) of a categorical head with illegal logits set to MASKED_LOGIT.

    Hand-rolled instead of ``torch.distributions.Categorical``: it is twice as fast for single-step rollouts.
    ``noise``: Gumbel samples ``[B, classes]`` to sample with instead of ``torch.multinomial``.
    """
    log_probs = torch.log_softmax(logits.masked_fill(~mask, MASKED_LOGIT), dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)
    if given is not None:
        choice = given
    elif deterministic:
        choice = log_probs.argmax(dim=-1)
    elif noise is not None:
        choice = (log_probs + noise).argmax(dim=-1)
    else:
        choice = torch.multinomial(probs, 1).squeeze(-1)
    return log_probs.gather(-1, choice.unsqueeze(-1)).squeeze(-1), entropy, choice


class MlpExtractor(nn.Module):
    """Separate policy and value towers (ported from v1) of ``depth`` layers each (linear, LayerNorm, ReLU; the policy
    tower's last activation Tanh)."""
    def __init__(self, input_size: int, hidden: int, depth: int = 3):
        super().__init__()
        self.output_dim = hidden

        def tower(last) -> nn.Sequential:
            layers: list[nn.Module] = []
            for i in range(depth):
                layers += [layer_init(nn.Linear(input_size if i == 0 else hidden, hidden)), nn.LayerNorm(hidden),
                           last() if i == depth - 1 else nn.ReLU()]
            return nn.Sequential(*layers)

        self.policy_net = tower(nn.Tanh)
        self.value_net = tower(nn.ReLU)

    def forward(self, features):
        """(policy_features, value_features)."""
        return self.policy_net(features), self.value_net(features)


class EntityEncoder(nn.Module):
    """Transformer over entity slots with a presence padding mask, mean-pooled over present slots (v1 port)."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments
    def __init__(self, num_types, num_features, embed_dim, d_model, heads, layers, ff_dim, out_dim):
        super().__init__()
        self.type_embedding = nn.Embedding(num_types, embed_dim)
        self.input_proj = layer_init(nn.Linear(num_features + embed_dim, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, dim_feedforward=ff_dim,
                                                   batch_first=True, dropout=0.0)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers, enable_nested_tensor=False)
        self.output_proj = layer_init(nn.Linear(d_model, out_dim))
        self.output_dim = out_dim

    def forward(self, entity_features, entity_types):
        """(B, S, F), (B, S) → (B, out_dim)."""
        embedded = self.type_embedding(entity_types.long())
        projected = self.input_proj(torch.cat([entity_features, embedded], dim=-1))

        empty = entity_features[..., 0] <= 0
        safe = empty.clone()
        safe[:, 0] &= ~empty.all(dim=1)
        attended = self.transformer(projected, src_key_padding_mask=safe)

        present = (~empty).unsqueeze(-1).to(attended.dtype)
        pooled = (attended * present).sum(dim=1) / present.sum(dim=1).clamp(min=1.0)
        return torch.relu(self.output_proj(pooled))


class GridEncoder(nn.Module):
    """Tile-class grid → vector: tile embedding, 3 small conv layers, one linear layer."""
    def __init__(self, num_classes, height, width, config: ModelConfig):
        super().__init__()
        self.tile_embedding = nn.Embedding(num_classes, config.tile_embed_dim)
        layers = []
        channels = config.tile_embed_dim
        for i, out_channels in enumerate(config.grid_channels):
            stride = 1 if i == 0 else 2
            layers += [layer_init(nn.Conv2d(channels, out_channels, 3, stride=stride, padding=1)), nn.ReLU()]
            channels = out_channels
        self.body = nn.Sequential(*layers, nn.Flatten())
        with torch.no_grad():
            flat = self.body(torch.zeros(1, config.tile_embed_dim, height, width)).shape[1]
        self.head = nn.Sequential(layer_init(nn.Linear(flat, config.grid_out_dim)), nn.ReLU())
        self.output_dim = config.grid_out_dim

    def forward(self, grid):
        """(B, H, W) int → (B, out)."""
        embedded = self.tile_embedding(grid.long()).permute(0, 3, 1, 2)
        return self.head(self.body(embedded))


@dataclass
class PolicyOutput:
    """Everything one policy evaluation produces (log-probs/entropies per head for diagnostics)."""
    actions: torch.Tensor          # [B, 3] int64
    log_prob: torch.Tensor         # [B] joint log-prob over the heads that apply
    entropy: torch.Tensor          # [B] summed entropy over the heads that apply
    value: torch.Tensor            # [B]
    head_entropy: dict             # name → [B] entropy (0 where the head doesn't apply)
    head_applies: dict             # name → [B] bool
    head_log_prob: dict            # name → [B] log-prob of that head's choice (0 where the head doesn't apply)
    aux: Optional[dict] = None     # a lab network's auxiliary outputs (``nets.Heads.aux``); None for ZeldaPolicy


class ZeldaPolicy(nn.Module):
    """Actor-critic for one specialist.  Same architecture for every specialist; only weights differ."""
    arch = 'zelda'      # triforce.nets: a checkpoint without model_config['arch'] is this network

    def __init__(self, observation_space: Optional[spaces.Dict] = None, config: ModelConfig | dict | None = None):
        super().__init__()
        if isinstance(config, dict):
            config = ModelConfig.from_dict(config)
        config = config or ModelConfig()
        if observation_space is not None:
            config.obs_spec = obs_spec_from_space(observation_space)
        if not config.obs_spec:
            raise ValueError("ZeldaPolicy needs an observation space or a config with obs_spec")
        config.obs_spec = policy_spec(config.obs_spec)
        self.config = config
        spec = config.obs_spec

        self.room_embedding = nn.Embedding(spec[ROOM_KEY]['vocab'], config.room_embed_dim)
        num_slots, num_features = spec[ENTITY_FEATURES_KEY]['shape']
        assert spec[ENTITY_TYPES_KEY]['shape'] == [num_slots], "entity_types and entity_features slot mismatch"
        self.entity_encoder = EntityEncoder(spec[ENTITY_TYPES_KEY]['vocab'], num_features, config.entity_embed_dim,
                                            config.entity_d_model, config.entity_heads, config.entity_layers,
                                            config.entity_ff_dim, config.entity_out_dim)
        height, width = spec[GRID_KEY]['shape']
        self.grid_encoder = GridEncoder(spec[GRID_KEY]['vocab'], height, width, config)

        self.vector_keys = sorted(k for k, v in spec.items() if k not in _SPECIAL_KEYS)
        for key in self.vector_keys:
            if spec[key]['vocab'] is not None or len(spec[key]['shape']) != 1:
                raise ValueError(f"Observation key '{key}' must be a 1-D float vector")
        vector_size = sum(spec[k]['shape'][0] for k in self.vector_keys)

        features = config.room_embed_dim + self.entity_encoder.output_dim + self.grid_encoder.output_dim + vector_size
        self.feature_dim = features
        hidden = config.hidden_dim
        self.mlp_extractor = MlpExtractor(features, hidden, config.tower_depth)

        self.kind_head = layer_init(nn.Linear(hidden, NUM_KINDS), std=0.01)
        self.kind_condition = layer_init(nn.Linear(hidden, hidden))
        self.kind_embedding = nn.Embedding(NUM_KINDS, hidden)
        self.direction_head = layer_init(nn.Linear(hidden, NUM_DIRECTIONS), std=0.01)
        self.duration_head = layer_init(nn.Linear(hidden, NUM_DURATIONS), std=0.01)
        self.value_head = layer_init(nn.Linear(hidden, 1), std=1.0)

    # ------------------------------------------------------------------ inputs

    def _batch(self, obs) -> dict:
        """Converts numpy/tensor observations to batched tensors on this module's device.  Keys outside this
        network's ``obs_spec`` (newer observation blocks an older checkpoint never saw) are dropped, except the
        action mask."""
        device = self.kind_head.weight.device
        result = {}
        for key, value in obs.items():
            spec = self.config.obs_spec.get(key)
            if spec is None and key != MASK_KEY:
                continue
            tensor = torch.as_tensor(value, device=device)
            if spec is not None and tensor.dim() == len(spec['shape']):
                tensor = tensor.unsqueeze(0)
            result[key] = tensor
        return result

    def _features(self, obs: dict) -> torch.Tensor:
        room = self.room_embedding(obs[ROOM_KEY].long().reshape(-1))
        entities = self.entity_encoder(obs[ENTITY_FEATURES_KEY].float(), obs[ENTITY_TYPES_KEY])
        grid = self.grid_encoder(obs[GRID_KEY])
        blocks = [room, entities, grid] + [obs[k].float() for k in self.vector_keys]
        return torch.cat(blocks, dim=-1)

    def forward(self, obs):
        """(policy_features [B, H], value [B])."""
        obs = self._batch(obs)
        policy_features, value_features = self.mlp_extractor(self._features(obs))
        return policy_features, self.value_head(value_features).view(-1)

    def get_value(self, obs) -> torch.Tensor:
        """Value estimate [B]."""
        obs = self._batch(obs)
        _, value_features = self.mlp_extractor(self._features(obs))
        return self.value_head(value_features).view(-1)

    def heads(self, obs, state=None):
        """(``nets.Heads``, None): the raw logits of every kind's heads and the value, the lab's interface
        (``triforce.nets``), so the network can also be served (``nets.serve``) like an experimental one."""
        from .nets.base import Heads  # pylint: disable=import-outside-toplevel,cyclic-import
        del state
        obs = self._batch(obs)
        policy_features, value_features = self.mlp_extractor(self._features(obs))
        conditioned = torch.relu(self.kind_condition(policy_features).unsqueeze(1) + self.kind_embedding.weight)
        return Heads(self.kind_head(policy_features), self.direction_head(conditioned),
                     self.duration_head(conditioned), self.value_head(value_features).view(-1)), None

    # ------------------------------------------------------------------ policy

    def evaluate(self, obs, mask=None, actions=None, deterministic=False, noise=None) -> PolicyOutput:
        """Samples (or scores the given) factored actions under the action mask.

        ``noise``: ``[B, NOISE_SIZE]`` Gumbel samples to sample with (see the module docstring); skips the
        empty-kind-mask check, which needs a device sync."""
        # pylint: disable=too-many-locals
        obs = self._batch(obs)
        mask = self._mask(obs, mask)

        policy_features, value_features = self.mlp_extractor(self._features(obs))
        value = self.value_head(value_features).view(-1)
        batch = policy_features.shape[0]
        rows = torch.arange(batch, device=mask.device)

        kind_mask = mask[:, :NUM_KINDS]
        dir_masks = mask[:, NUM_KINDS:NUM_KINDS + NUM_KINDS * NUM_DIRECTIONS].view(batch, NUM_KINDS, NUM_DIRECTIONS)
        dur_masks = mask[:, NUM_KINDS + NUM_KINDS * NUM_DIRECTIONS:].view(batch, NUM_KINDS, NUM_DURATIONS)
        if noise is None and not kind_mask.any(dim=-1).all():
            bad = int((~kind_mask.any(dim=-1)).nonzero()[0, 0])
            raise ValueError(f"Empty kind mask in batch element {bad}: {mask[bad].tolist()}")
        kind_noise = dir_noise = dur_noise = None
        if noise is not None:
            noise = torch.as_tensor(noise, device=mask.device)
            kind_noise, dir_noise, dur_noise = split_noise(noise)

        if actions is not None:
            actions = torch.as_tensor(actions, device=mask.device).long().view(batch, 3)
        kind_lp, kind_ent, kind = _masked_head(self.kind_head(policy_features), kind_mask,
                                               None if actions is None else actions[:, 0], deterministic, kind_noise)

        conditioned = torch.relu(self.kind_condition(policy_features) + self.kind_embedding(kind))
        dir_lp, dir_ent, direction, dir_applies = self._sub_head(
            self.direction_head(conditioned), dir_masks[rows, kind],
            None if actions is None else actions[:, 1], deterministic, dir_noise)
        dur_lp, dur_ent, duration, dur_applies = self._sub_head(
            self.duration_head(conditioned), dur_masks[rows, kind],
            None if actions is None else actions[:, 2], deterministic, dur_noise)

        # v1's forced-type rule: with one legal kind, the kind head contributes nothing.
        kind_applies = kind_mask.sum(dim=-1) > 1
        kind_lp = torch.where(kind_applies, kind_lp, 0.0)
        kind_ent = torch.where(kind_applies, kind_ent, 0.0)

        if actions is None:
            actions = torch.stack([kind, direction, duration], dim=-1)

        return PolicyOutput(actions=actions,
                            log_prob=kind_lp + dir_lp + dur_lp,
                            entropy=kind_ent + dir_ent + dur_ent,
                            value=value,
                            head_entropy={'kind': kind_ent, 'direction': dir_ent, 'duration': dur_ent},
                            head_applies={'kind': kind_applies, 'direction': dir_applies, 'duration': dur_applies},
                            head_log_prob={'kind': kind_lp, 'direction': dir_lp, 'duration': dur_lp})

    @staticmethod
    def _sub_head(logits, row_mask, given, deterministic, noise=None):
        """Log-prob, entropy, chosen index, applies for a kind-conditioned head; zeros where the row is empty."""
        applies = row_mask.any(dim=-1)
        safe_mask = row_mask | ~applies.unsqueeze(-1)
        log_prob, entropy, choice = _masked_head(logits, safe_mask, given, deterministic, noise)
        return (torch.where(applies, log_prob, 0.0), torch.where(applies, entropy, 0.0),
                torch.where(applies, choice, 0), applies)

    def _mask(self, obs: dict, mask) -> torch.Tensor:
        """The flat action mask ``[B, MASK_SIZE]`` (bool, this module's device): ``mask``, else the batch's own."""
        if mask is None:
            mask = obs[MASK_KEY]
        mask = torch.as_tensor(mask, device=self.kind_head.weight.device).bool()
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)
        assert mask.shape[-1] == MASK_SIZE, f"mask has {mask.shape[-1]} entries, expected {MASK_SIZE}"
        return mask

    def joint_log_probs(self, obs, mask=None) -> torch.Tensor:
        """Log-prob ``[B, NUM_KINDS * NUM_DIRECTIONS * NUM_DURATIONS]`` of every joint action, index ``kind * 32 +
        direction * 4 + duration`` (the search's ``search_policy`` order), ``-inf`` for illegal ones; differentiable.

        The factorization ``evaluate(actions=...)`` scores: log p(kind) (0 with one legal kind) + log p(direction |
        kind) + log p(duration | kind), where a kind-conditioned head whose row is all masked contributes 0 and only
        its index 0 is legal.  The Rust ``Policy.joint_log_probs`` computes the same (tests/native/test_search.py)."""
        obs = self._batch(obs)
        mask = self._mask(obs, mask)
        policy_features = self.mlp_extractor.policy_net(self._features(obs))
        batch = policy_features.shape[0]
        kind_mask = mask[:, :NUM_KINDS]
        dir_masks = mask[:, NUM_KINDS:NUM_KINDS + NUM_KINDS * NUM_DIRECTIONS].view(batch, NUM_KINDS, NUM_DIRECTIONS)
        dur_masks = mask[:, NUM_KINDS + NUM_KINDS * NUM_DIRECTIONS:].view(batch, NUM_KINDS, NUM_DURATIONS)

        kind_lp = torch.log_softmax(self.kind_head(policy_features).masked_fill(~kind_mask, MASKED_LOGIT), dim=-1)
        kind_lp = torch.where((kind_mask.sum(dim=-1) > 1).unsqueeze(-1), kind_lp, 0.0)
        # Every kind's conditioning at once: [B, K, H].
        conditioned = torch.relu(self.kind_condition(policy_features).unsqueeze(1) + self.kind_embedding.weight)
        dir_lp, dir_legal = self._joint_sub_head(self.direction_head(conditioned), dir_masks)
        dur_lp, dur_legal = self._joint_sub_head(self.duration_head(conditioned), dur_masks)

        joint = (kind_lp[:, :, None, None] + dir_lp[:, :, :, None]) + dur_lp[:, :, None, :]
        legal = kind_mask[:, :, None, None] & dir_legal[:, :, :, None] & dur_legal[:, :, None, :]
        return joint.masked_fill(~legal, float('-inf')).reshape(batch, -1)

    @staticmethod
    def _joint_sub_head(logits, row_masks):
        """(log-probs, legal) ``[B, K, n]`` of a kind-conditioned head for every kind, as ``_sub_head`` scores
        them: a kind whose row is all masked contributes 0 and has only index 0 legal."""
        applies = row_masks.any(dim=-1, keepdim=True)
        safe_mask = row_masks | ~applies
        log_probs = torch.log_softmax(logits.masked_fill(~safe_mask, MASKED_LOGIT), dim=-1)
        first = torch.arange(row_masks.shape[-1], device=row_masks.device) == 0
        return torch.where(applies, log_probs, 0.0), torch.where(applies, row_masks, first)

    def get_action(self, obs, mask=None, deterministic=False) -> torch.Tensor:
        """Actions [B, 3]."""
        return self.evaluate(obs, mask, deterministic=deterministic).actions

    def head_entropies(self, obs, mask=None, actions=None) -> dict[str, float]:
        """Mean entropy per head over the samples where that head applies (for logging)."""
        out = self.evaluate(obs, mask, actions)
        result = {}
        for name, entropy in out.head_entropy.items():
            applies = out.head_applies[name]
            result[f"entropy/{name}"] = float(entropy[applies].mean()) if applies.any() else 0.0
            result[f"applies/{name}"] = float(applies.float().mean())
        return result

    def parameter_count(self) -> int:
        """Trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def to_native(self, wand: Optional[bool] = None):  # pylint: disable=unused-argument
        """The same network as a Rust ``_native.Policy`` (``crates/policy``): the config and float32 copies of the
        weights. Rollouts, evaluation and replays act with it; torch stays the learner.  ``wand``
        (``nets.LabNet.to_native``'s) changes nothing: the pool finds the network's keys in its own layout."""
        from ._native import Policy  # pylint: disable=import-outside-toplevel
        weights = {name: value.detach().to('cpu', torch.float32).contiguous().numpy()
                   for name, value in self.state_dict().items()}
        return Policy(json.dumps(self.config.to_dict()), weights)


_FIRST_LAYERS = ('mlp_extractor.policy_net.0.weight', 'mlp_extractor.value_net.0.weight')


def widen_policy(network: ZeldaPolicy, obs_spec: dict) -> ZeldaPolicy:
    """``network`` rebuilt for the larger layout ``obs_spec``: its own layout plus new float vector keys.  Every
    weight is copied; the tower inputs of the new keys' features start at zero, so the widened network computes
    exactly what ``network`` does whatever the new keys hold, and training can grow them from there.  A key whose
    shape changed (features added to ``entity_features``, ``link``, ``room_state``) is refused: that is a new
    observation schema, widened by name by ``triforce convert-model``."""
    old_spec = network.config.obs_spec
    obs_spec = policy_spec(obs_spec)
    for key, entry in old_spec.items():
        if obs_spec.get(key) != entry:
            raise ValueError(f"Can't widen: observation key '{key}' is {entry}, the new layout has "
                             f"{obs_spec.get(key)} (features added to a key are widened by name by `triforce "
                             "convert-model`)")
    added = set(obs_spec) - set(old_spec)
    bad = sorted(k for k in added if k in _SPECIAL_KEYS or obs_spec[k]['vocab'] is not None
                 or len(obs_spec[k]['shape']) != 1)
    if bad:
        raise ValueError(f"Can't widen with {bad}: only new 1-D float vector keys can start at zero")
    config = ModelConfig.from_dict({**network.config.to_dict(), 'obs_spec': obs_spec})
    with weights_overwritten():     # every entry of its state is set below
        wide = ZeldaPolicy(config=config).to(next(network.parameters()).device)
    # Feature columns: room, entities, grid, then the vector keys (sorted) in each network's layout.
    prefix = network.feature_dim - sum(old_spec[k]['shape'][0] for k in network.vector_keys)
    old_columns, new_columns = list(range(prefix)), list(range(prefix))
    new_offsets, offset = {}, prefix
    for key in wide.vector_keys:
        new_offsets[key], offset = offset, offset + obs_spec[key]['shape'][0]
    offset = prefix
    for key in network.vector_keys:
        size = old_spec[key]['shape'][0]
        old_columns += range(offset, offset + size)
        new_columns += range(new_offsets[key], new_offsets[key] + size)
        offset += size
    state = network.state_dict()
    with torch.no_grad():
        for name, value in wide.state_dict().items():
            if name in _FIRST_LAYERS:
                value.zero_()
                value[:, new_columns] = state[name][:, old_columns]
            else:
                value.copy_(state[name])
    return wide

"""Model registry (design §9): ``<models>/<specialist>/<run-id>/ckpt.pt`` plus ``<models>/<specialist>/promoted``.

A checkpoint is a dict with ``obs_schema_version``, ``action_schema_version``, ``specialist``, ``model_config``
(including the observation layout, so the network can be rebuilt from it alone), ``state_dict``,
``optimizer``, ``iterations``, ``steps``, ``metrics``.  Whether this code can load a model is decided by those schema
numbers alone (``schema_problem``; AGENTS.md "Versioning"), never by the repo version: loading raises
``SchemaMismatchError`` unless its action schema is the current one, its network architecture
(``model_config['arch']``) one this code builds, and its observation schema the current one or an older one from
``OLDEST_OBS_SCHEMA`` on whose layout (``model_config['obs_spec']``) is a subset of the current ``OBS_SPEC``: every
key it reads still exists with the same shape and vocabulary.  The network reads only its own keys.

The models root is, in order: the ``root`` argument (``--models-dir``); the team this process plays (``--team``,
handed to child processes as ``$TRIFORCE_TEAM``: ``use_team``), as a read-only old-style folder of links into the
shared store (``store.team_view``); ``$TRIFORCE_MODELS_DIR``; ``<repo>/models`` while it exists (the layout before
the store, until the lead's reconciliation); the store's current team; ``<repo>/models``.  ``team_in_use`` says
whether a store team plays (a training then allocates its run in the store, an evaluation files its result by job).

How a run's model acts (better-play §6b) is ``<run dir>/act``: ``<mode> <sha1 of ckpt.pt>``, ``mode`` being an act
mode spelling (docs/rust-actor.md "Act modes": ``sample``, the default when the file is absent, ``argmax``,
``temperature:T``, ``floor:P``, ``minp:R``, ``topp:P``, ``escape:N``, ``relax:N`` and ``+`` combinations, optionally
with a foresight part ``+guard:K`` or ``+plan:K:S[:R]`` and followed by ``+low:H:MODE`` for low health;
``parse_act`` gives the canonical spelling), chosen by evaluating and set with ``promote --act``.  The mode belongs to
the weights it was measured for: when ``ckpt.pt`` no longer has that
hash (retrained or replaced in place) or the file is the old one-word format, ``act_mode`` warns and returns
``sample``.  Chains, the watch player and evaluation follow it unless told otherwise.

Checkpoints load with ``torch.load(weights_only=True)`` (no pickled code runs); ``save_checkpoint`` keeps
``metrics`` plain floats/ints so that stays true.

Every run dir also carries ``version``: the triforce version (``triforce.__version__``) that saved the checkpoint,
written by ``save_checkpoint`` (provenance: which code trained it; copied with the checkpoint by numbered checkpoints
and ``select-checkpoint``).  It decides nothing about loading.

Numbered checkpoints (``train --checkpoint-every N``, round 25): ``<run dir>/checkpoints/it<iteration:06d>/`` each
hold a copy of ``ckpt.pt`` as saved at that iteration with its own ``version`` and ``act`` (bound to that copy's
sha1), so a numbered checkpoint dir is used wherever a run dir is (``eval-chain --checkpoint NAME=DIR``, ``evaluate
--checkpoint DIR``, ``train --load DIR``); ``snapshot_checkpoint`` writes one, ``list_snapshots`` lists them.

CLI: ``python -m triforce.registry list <specialist>`` / ``promote <specialist> <run-id> [--act MODE]``.
"""

import argparse
import hashlib
import json
import numbers
import os
import pickle
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import torch

from . import __version__, paths, store
from ._native import (ACTION_SCHEMA_VERSION, OBS_SCHEMA_VERSION, OBS_SPEC, OLDEST_ACTION_SCHEMA, OLDEST_OBS_SCHEMA,
                      WAND_ACTION_SCHEMA, WAND_OBS_SCHEMA, WAND_OBS_SPEC)
from ._native import act_mode as act_mode_spelling
from ._native import routes as native_routes
from .model import WAND_KEY

MODELS_DIR_ENV = 'TRIFORCE_MODELS_DIR'
TEAM_ENV = store.TEAM_ENV
CHECKPOINT_NAME = 'ckpt.pt'
PROMOTED_NAME = 'promoted'
LATE_NAME = 'late'          # late.<route>: the family's key on a route's steps from its own_models_until on (round 38)
ROOM_NAME = 'room'          # room.<route>.<room>: a room slot's run, that room on every step of the route (2.0.3.0)
ACT_NAME = 'act'
VERSION_NAME = 'version'
SNAPSHOTS_NAME = 'checkpoints'
# The act mode of the whole project (round 23, decided Nov 14; docs/decisions.md "One act mode"): evaluation,
# chains, the early-stop confirmation, a run without an ``act`` file, and play (``PLAY_ACT``).
ACT_RULE = 'temperature:0.5+relax:16'
DEFAULT_ACT = ACT_RULE
# The honest planner (round 25, the owner's decision of Nov 16; docs/decisions.md "The honest planner beside the
# models"): the project's rule with one-step foresight against one future whose random numbers are redrawn
# (docs/rust-actor.md "Foresight"). A second, labelled act mode beside the models alone (chain reports, the golden
# path, play, a teacher to try); never a default.
PLAN_ACT = f'{ACT_RULE}+plan:16:1'
# ``--act model``: each model acts by its own act mode.
MODEL_ACT = 'model'
# The main route (phase X, the owner, Nov 19): the route every tool plays and measures when none is named
# (`play-zelda.py`, `zelda-headless.py` and the golden path, `zelda-map.py`, `triforce eval-chain`, `eval-batch
# --chains` and the chains script `scripts/experiments/r56_chains.sh`). `d3first` since 2.0.0.0: its golden path
# reached the ending ("d3 will be the main run when it works ... d2 will be the secondary"); `d2first` by `--route
# d2first`. The engine's `DEFAULT_ROUTE` (`zelda::game_map`) is another thing: the route of bare start-state names,
# `d2first` for good.
MAIN_ROUTE = 'd3first'


def parse_act(text: str, allow_model: bool = False) -> str:
    """The canonical spelling of act mode ``text`` (``_native.act_mode``; ``model`` too with ``allow_model``);
    raises ValueError for anything else."""
    if allow_model and text == MODEL_ACT:
        return MODEL_ACT
    return act_mode_spelling(text)


def act_argument(allow_model: bool = True):
    """An argparse ``type`` for ``--act``: the canonical spelling, or an argparse error naming the problem."""
    def parse(text: str) -> str:
        try:
            return parse_act(text, allow_model)
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from None
    parse.__name__ = 'act mode'
    return parse


# ``%%``: argparse formats help strings.
ACT_HELP = ("act mode: sample, argmax, temperature:T, floor:P, minp:R, topp:P, escape:N, relax:N or a '+' "
            "combination, optionally with foresight (+guard:K: try the action against the game's own future and take "
            "the next of the K best that loses no health; +plan:K:S[:R]: the same against S futures with the game's "
            "random numbers redrawn, refused when it loses health in more than the share R of them) and followed by "
            "+low:H:MODE (MODE while Link holds H hearts or fewer, or H%% of his maximum); teacher aids and test tools, "
            "never a version's games: +spoil, the spoil aid (docs/spoil-aid.md), and +hits:K:S:R:A:N, the hit aid "
            "(plan that also minds a Bubble's touch and the A frames after the action, silent after N decisions without "
            "progress; docs/rust-actor.md \"The hit aid\") (docs/rust-actor.md \"Act modes\")")


def teacher_aid_act(act) -> bool:
    """Act mode ``act`` carries a teacher aid (``+spoil``, ``docs/spoil-aid.md``; ``+hits:...``, docs/rust-actor.md
    "The hit aid"): for teachers and tests, never the full model's."""
    return bool(act) and any(part == 'spoil' or 'hits:' in part for part in str(act).split('+'))


AID_REFUSED = ("the spoil aid (+spoil) and the hit aid (+hits) are teacher aids and test tools, never a version's games "
               "(the owner's rule of Dec 12: the full model gets no engine-side corrections; docs/spoil-aid.md, "
               "docs/rust-actor.md \"The hit aid\")")


# How the play tools (play-zelda.py with its live cell, zelda-headless.py, the golden path) act by default: never
# argmax, so every run differs (round 23, docs/experiments/round23.md §10). Every play tool reads this one constant.
PLAY_ACT = ACT_RULE


def draws(mode: str) -> bool:
    """Whether act mode ``mode`` draws every decision at random (``sample``, the rules, and ``relax``: a rule's draw,
    a plain one when stalled), unlike ``argmax`` and ``escape`` (argmax until stalled); with ``+low:H:MODE`` both
    parts must draw."""
    return all(style != 'argmax' and 'escape:' not in style for style in _styles(parse_act(mode)))


def _styles(mode: str) -> list:
    """The styles of canonical act mode ``mode``: the normal one, and the low-health one when it has ``+low:H:``."""
    normal, low, rest = mode.partition('+low:')
    return [normal, rest.split(':', 1)[1]] if low else [normal]


def act_override(choice: str) -> Optional[str]:
    """A command line ``--act`` choice as an override: None for ``model`` (each model's act mode), else the
    canonical spelling every model acts by."""
    choice = parse_act(choice, allow_model=True)
    return None if choice == MODEL_ACT else choice


class SchemaMismatchError(ValueError):
    """A checkpoint this code can't load: another action schema or network architecture, or an observation schema
    it doesn't read (``schema_problem``)."""


def obs_schema_version() -> int:
    """The current observation schema version (the native observation builder's)."""
    return OBS_SCHEMA_VERSION


def models_root(root: Optional[str | os.PathLike] = None) -> Path:
    """Resolves the models directory (the module docstring's order)."""
    if root is not None:
        return Path(root)
    spec = os.environ.get(TEAM_ENV, '').strip()
    if spec:
        return store.team_view(spec)
    if os.environ.get(MODELS_DIR_ENV):
        return Path(os.environ[MODELS_DIR_ENV])
    legacy = paths.legacy_models_dir()
    if not legacy.exists() and paths.store_exists() and paths.current_team():
        return store.team_view(paths.CURRENT)
    return legacy


def use_team(spec: Optional[str], models_dir=None) -> Optional[dict]:
    """``--team SPEC`` (``store.parse_team_spec``: ``NAME[+SLOT=RUN]...``): this process and its children play that
    team (``$TRIFORCE_TEAM``); returns its effective team (``store.effective_team``), None without ``spec``.  Refused
    beside ``--models-dir``; a team that does not resolve exits naming what is missing.  Every tool calls it at its
    start: the first call prints which networks it plays and why (``say_models``)."""
    team = None
    if spec is not None:
        if models_dir is not None:
            raise SystemExit("--team and --models-dir name two teams: give one (--models-dir is the layout before "
                             "the store)")
        try:
            team = store.team_of(spec)
        except (store.StoreError, paths.MissingError) as error:
            raise SystemExit(f"--team {spec}: {error}") from error
        os.environ[TEAM_ENV] = spec
    if not _SAID:
        _SAID.append(say_models(models_dir))
    return team


_SAID: list = []        # use_team's line, said once a process


def team_in_use(root=None) -> Optional[dict]:
    """The effective store team ``models_root(root)`` resolves to, None for a models folder (``--models-dir``,
    ``$TRIFORCE_MODELS_DIR``, ``<repo>/models``)."""
    if root is not None:
        return None
    spec = os.environ.get(TEAM_ENV, '').strip()
    if spec:
        return store.team_of(spec)
    if os.environ.get(MODELS_DIR_ENV) or paths.legacy_models_dir().exists():
        return None
    if paths.store_exists() and paths.current_team():
        return store.team_of(paths.CURRENT)
    return None


def models_source(root=None) -> str:
    """Which networks a tool plays and why, as one line (``say_models`` prints it, manifests carry it)."""
    team = team_in_use(root)
    if team is not None:
        spec = os.environ.get(TEAM_ENV, '').strip()
        why = ('--team' if spec else 'current: this checkout has no models folder and no --models-dir')
        return f"store team {team['name']} ({why}; sha256 {team['sha256'][:12]})"
    if root is not None:
        return f"--models-dir {root} (the layout before the store)"
    if os.environ.get(MODELS_DIR_ENV):
        return f"$TRIFORCE_MODELS_DIR {os.environ[MODELS_DIR_ENV]} (the layout before the store)"
    legacy = paths.legacy_models_dir()
    if legacy.exists():
        return f"{legacy} (this checkout's own folder, the layout before the store)"
    return f"{legacy} (missing: no store team and no models folder)"


def say_models(root=None) -> str:
    """Prints ``models: <models_source>`` to stderr (stdout is often read by programs), at a tool's start; returns
    the line."""
    line = models_source(root)
    print(f"models: {line}", file=sys.stderr, flush=True)
    return line


def new_run_id() -> str:
    """A sortable, unique-enough run id."""
    return time.strftime('%Y%m%d-%H%M%S') + f'-{os.getpid() % 10000:04d}'


def run_dir(specialist: str, run_id: str, root=None) -> Path:
    """``<models>/<specialist>/<run-id>``."""
    return models_root(root) / specialist / run_id


def checkpoint_path(specialist: str, run_id: str, root=None) -> Path:
    """``<models>/<specialist>/<run-id>/ckpt.pt``."""
    return run_dir(specialist, run_id, root) / CHECKPOINT_NAME


def schema_numbers(network) -> dict:
    """The two schema numbers a checkpoint of ``network`` is written under: the wand's with its keys in the layout."""
    wand = WAND_KEY in (network.config.to_dict().get('obs_spec') or {})
    return {'obs_schema_version': WAND_OBS_SCHEMA if wand else obs_schema_version(),
            'action_schema_version': WAND_ACTION_SCHEMA if wand else ACTION_SCHEMA_VERSION}


def save_checkpoint(specialist: str, run_id: str, network, optimizer=None, *, iterations: int = 0, steps: int = 0,
                    metrics: Optional[dict] = None, root=None, extra: Optional[dict] = None,
                    split_swing: bool = False) -> Path:
    """Writes ``ckpt.pt`` atomically and returns its path.  ``network`` is a ``model.ZeldaPolicy``.  ``split_swing``:
    the run that trained it offered the split swing (``split_trained``; ``split_problem`` reads it).  A network with the
    wand's keys in its layout (100%'s) is written under the wand's two schemas."""
    # pylint: disable=too-many-arguments
    path = checkpoint_path(specialist, run_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        **schema_numbers(network),
        'split_swing': bool(split_swing),
        'specialist': specialist,
        'run_id': run_id,
        'model_config': network.config.to_dict(),
        'state_dict': {k: v.detach().cpu() for k, v in network.state_dict().items()},
        'optimizer': optimizer.state_dict() if optimizer is not None else None,
        'iterations': int(iterations),
        'steps': int(steps),
        'metrics': _plain_metrics(metrics or {}),
        **(extra or {}),
    }
    tmp = path.with_suffix('.tmp')
    torch.save(checkpoint, tmp)
    os.replace(tmp, path)
    write_model_version(path)
    return path


def snapshot_dir(run: Path, iteration: int) -> Path:
    """``<run dir>/checkpoints/it<iteration:06d>``: the numbered checkpoint of ``iteration``."""
    return Path(run) / SNAPSHOTS_NAME / f'it{int(iteration):06d}'


def snapshot_checkpoint(checkpoint, iteration: int, keep: int = 0) -> Path:
    """Copies the run's ``ckpt.pt`` (``checkpoint``: the file or its run dir, as just saved at ``iteration``) into
    its numbered checkpoint dir (``snapshot_dir``) with the run's version stamp and act mode, the act bound to the
    copy's sha1; ``keep`` > 0 then removes all but the newest ``keep`` numbered checkpoints.  Returns the dir."""
    ckpt = _resolve(checkpoint)
    target = snapshot_dir(ckpt.parent, iteration)
    target.mkdir(parents=True, exist_ok=True)
    tmp = target / f'.{CHECKPOINT_NAME}.{os.getpid()}.tmp'
    shutil.copyfile(ckpt, tmp)
    os.replace(tmp, target / CHECKPOINT_NAME)
    write_model_version(target, model_version(ckpt) or __version__)
    set_act_mode(target, act_mode(ckpt))
    if keep > 0:
        for _, old in list_snapshots(ckpt.parent)[:-keep]:
            shutil.rmtree(old)
    return target


def list_snapshots(run) -> list[tuple[int, Path]]:
    """(iteration, dir) of a run dir's numbered checkpoints that hold a ``ckpt.pt``, oldest first."""
    base = Path(run) / SNAPSHOTS_NAME
    if not base.is_dir():
        return []
    found = []
    for path in base.iterdir():
        if path.name.startswith('it') and path.name[2:].isdigit() and (path / CHECKPOINT_NAME).is_file():
            found.append((int(path.name[2:]), path))
    return sorted(found)


def _plain_metrics(metrics: dict) -> dict:
    """``metrics`` with numpy/torch scalars as Python floats/ints, so the checkpoint loads with
    ``weights_only=True``."""
    def plain(value):
        if isinstance(value, (bool, str)) or value is None:
            return value
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        if isinstance(value, numbers.Integral):
            return int(value)
        if isinstance(value, numbers.Real):
            return float(value)
        if hasattr(value, 'item'):      # 0-d tensors / arrays
            return plain(value.item())
        raise TypeError(f"checkpoint metric value {value!r} ({type(value).__name__}) is not a plain number")
    return {str(key): plain(value) for key, value in metrics.items()}


def model_version(checkpoint) -> Optional[str]:
    """The triforce version that saved the model in ``checkpoint`` (file or run dir), as provenance: its run dir's
    ``version`` file, None when there is none."""
    try:
        return (_resolve(checkpoint).parent / VERSION_NAME).read_text(encoding='utf-8').strip()
    except FileNotFoundError:
        return None


def write_model_version(checkpoint, version: str = __version__) -> Path:
    """Writes ``version`` into the run dir of ``checkpoint`` (file or run dir) atomically; returns the ``version``
    file."""
    path = _resolve(checkpoint).parent / VERSION_NAME
    tmp = path.with_name(f'.{VERSION_NAME}.{os.getpid()}.tmp')
    tmp.write_text(version + '\n', encoding='utf-8')
    os.replace(tmp, path)
    return path


# The observation schema `triforce convert-model` widens to this code's layout (triforce/convert.py).
CONVERTIBLE_OBS_SCHEMA = 5
CONVERT_HINT = ("a schema 5 model is widened to this code's observation by `triforce convert-model RUN_DIR... --out "
                "DIR` (or `triforce --models-dir MODELS convert-model --promoted --out DIR`)")


def _resolve(path) -> Path:
    path = Path(path)
    return path / CHECKPOINT_NAME if path.is_dir() else path


_SHA1_CACHE: dict = {}


def checkpoint_sha1(checkpoint) -> str:
    """Hex sha1 of a checkpoint's ``ckpt.pt`` bytes (file or run dir); cached per (path, mtime, size)."""
    path = _resolve(checkpoint).resolve()
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    digest = _SHA1_CACHE.get(key)
    if digest is None:
        sha = hashlib.sha1()
        with open(path, 'rb') as file:
            for chunk in iter(lambda: file.read(1 << 20), b''):
                sha.update(chunk)
        digest = _SHA1_CACHE[key] = sha.hexdigest()
    return digest


def _torch_load(path: Path) -> dict:
    """``torch.load`` with the safe loader; a file that needs pickled code raises ``pickle.UnpicklingError``
    naming the path."""
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except pickle.UnpicklingError as error:
        raise pickle.UnpicklingError(f"{path}: not a plain checkpoint (refusing to unpickle code): {error}") from error


def _obs_layout_problem(checkpoint: dict) -> Optional[str]:
    """Why an older checkpoint's observation layout can't read current observations (None if it can)."""
    spec = (checkpoint.get('model_config') or {}).get('obs_spec')
    if not spec:
        return "no obs_spec in model_config"
    for key, entry in spec.items():
        current = OBS_SPEC.get(key) or WAND_OBS_SPEC.get(key)
        if current is None:
            return f"key '{key}' is not in the current observation"
        if list(entry.get('shape', ())) != list(current['shape']) or entry.get('vocab') != current['vocab']:
            return (f"key '{key}' is shape {list(entry.get('shape', ()))} vocab {entry.get('vocab')}, "
                    f"current is shape {list(current['shape'])} vocab {current['vocab']}")
    return None


def schema_problem(checkpoint: dict) -> Optional[str]:
    """Why this code can't load ``checkpoint`` (a loaded dict), None when it can: decided by the schema numbers and
    the network architecture it records (AGENTS.md "Versioning"), never by its run's ``version``."""
    action, obs = checkpoint.get('action_schema_version'), checkpoint.get('obs_schema_version')
    if reads_wand(checkpoint) or action == WAND_ACTION_SCHEMA or obs == WAND_OBS_SCHEMA:
        # A 100% network's two schemas and its keys go together: no older one has them.
        if (action, obs) != (WAND_ACTION_SCHEMA, WAND_OBS_SCHEMA) or not reads_wand(checkpoint):
            return (f"action schema {action}, observation schema {obs}, the magic wand's keys "
                    f"{'in' if reads_wand(checkpoint) else 'not in'} its layout; a network with the wand has action "
                    f"schema {WAND_ACTION_SCHEMA}, observation schema {WAND_OBS_SCHEMA} and the keys")
        layout = _obs_layout_problem(checkpoint)
        return f"observation schema {obs}: {layout}" if layout is not None else _arch_problem(checkpoint)
    # Action schema 5 (the split swing) gave SWORD's and BEAMS' unused third head the form: a schema 4 network has
    # the same heads and shapes and plays unchanged while the split is masked (its family's switch off).
    if not isinstance(action, int) or not OLDEST_ACTION_SCHEMA <= action <= ACTION_SCHEMA_VERSION:
        return f"action schema {action}, this code reads schemas {OLDEST_ACTION_SCHEMA} to {ACTION_SCHEMA_VERSION}"
    if not isinstance(obs, int) or not OLDEST_OBS_SCHEMA <= obs <= OBS_SCHEMA_VERSION:
        hint = f"; {CONVERT_HINT}" if obs == CONVERTIBLE_OBS_SCHEMA else ""
        return f"observation schema {obs}, this code reads schemas {OLDEST_OBS_SCHEMA} to {OBS_SCHEMA_VERSION}{hint}"
    layout = _obs_layout_problem(checkpoint) if obs < OBS_SCHEMA_VERSION else None
    if layout is not None:
        return f"observation schema {obs}: {layout}"
    return _arch_problem(checkpoint)


def _arch_problem(checkpoint: dict) -> Optional[str]:
    from . import nets  # pylint: disable=import-outside-toplevel,cyclic-import
    arch = nets.arch_of(checkpoint.get('model_config'))
    if arch not in nets.names():
        return f"network architecture {arch!r}, this code builds {nets.names()}"
    return None


def load_checkpoint(path, check_schema: bool = True) -> dict:
    """Loads a checkpoint (file or run directory).  Raises SchemaMismatchError when ``schema_problem`` finds one
    (naming the version that trained it, as provenance)."""
    path = _resolve(path)
    checkpoint = _torch_load(path)
    if check_schema:
        problem = schema_problem(checkpoint)
        if problem is not None:
            raise SchemaMismatchError(f"{path}: can't load this model: {problem} (trained by triforce "
                                      f"{model_version(path) or 'unknown'}; models load by their schemas, not "
                                      "by version)")
    return checkpoint


def split_on(config) -> bool:
    """``config`` (a ``SpecialistConfig``) offers the split swing: ``items: {split_swing: true}``."""
    return bool((config.to_dict().get('items') or {}).get('split_swing'))


def split_trained(configs) -> bool:
    """The ``split_swing`` stamp of a checkpoint a run training on ``configs`` saves: any of them offers the split."""
    return any(split_on(config) for config in configs)


def split_problem(checkpoint: dict, config) -> Optional[str]:
    """Why ``checkpoint`` (a loaded dict) can't play ``config`` (a ``SpecialistConfig``), None when it can: a family
    with ``items: {split_swing: true}`` offers the split, which a network never trained with it offered has never
    learned (its SPLIT odds are an untrained head's, docs/split-swing-design.md 2.7). The checkpoint's ``split_swing``
    stamp says (``save_checkpoint``), not its action schema: a schema 4 network saved again by this code is stamped
    schema 5 but has learned no more."""
    if not split_on(config) or checkpoint.get('split_swing'):
        return None
    action = checkpoint.get('action_schema_version')
    # Action schema 5 brought the split (SWORD/BEAMS d SPLIT).
    never = (f"action schema {action} has no split swing" if not isinstance(action, int) or action < 5 else
             "it was never trained with the split swing offered")
    return (f"{never}, and {config.name} turns it on (items: {{split_swing: true}}): train a network with the "
            "switch on, from scratch, or turn the switch off")


def check_split(checkpoint: dict, path, configs) -> None:
    """Raises SchemaMismatchError when ``split_problem`` refuses ``checkpoint`` (loaded from ``path``) for any of
    ``configs``: what a warm start is held to.  A network that plays them is held to ``check_forms``."""
    _refuse(checkpoint, path, configs, split_problem)


def wand_on(config) -> bool:
    """``config`` (a ``SpecialistConfig``) offers the magic wand in the swings: ``items: {wand: true}``."""
    return bool((config.to_dict().get('items') or {}).get('wand'))


def reads_wand(checkpoint: dict) -> bool:
    """The checkpoint's network has the wand's observation keys in its layout, and so its head: a 100% network."""
    return WAND_KEY in ((checkpoint.get('model_config') or {}).get('obs_spec') or {})


def wand_problem(checkpoint: dict, config) -> Optional[str]:
    """Why ``checkpoint`` can't play ``config`` for the magic wand's sake, None when it can: a task that offers the
    wand and a network that never knew it, or the other way round (any% and 100% are two networks)."""
    offered = wand_on(config)
    if offered == reads_wand(checkpoint):
        return None
    if offered:
        return (f"it knows nothing of the magic wand, and {config.name} offers it (items: {{wand: true}}): start a "
                "training of the 100% route from it (lab.train --load, with the 'wand' token group), or make a 100% "
                "network of it to play (python -m triforce.repair RUN --plays ROUTE --wand SHARE --out FILE)")
    return (f"it plays with the magic wand, and {config.name} doesn't offer it: a 100% network plays tasks with "
            "items: {wand: true}")


def check_forms(checkpoint: dict, path, configs) -> None:
    """Raises SchemaMismatchError when ``checkpoint`` (loaded from ``path``) can't play the swings any of ``configs``
    offers: the split's (``split_problem``) or the wand's (``wand_problem``)."""
    _refuse(checkpoint, path, configs, split_problem, wand_problem)


def _refuse(checkpoint: dict, path, configs, *checks) -> None:
    for config in configs:
        for check in checks:
            problem = check(checkpoint, config)
            if problem is not None:
                raise SchemaMismatchError(f"{path}: can't play this model: {problem}")


def load_model(path, check_schema: bool = True, obs_spec: Optional[dict] = None):
    """Rebuilds the network stored in a checkpoint: a ``ZeldaPolicy``, or the ``triforce.nets`` architecture its
    ``model_config['arch']`` names.  Returns (network, checkpoint).  With ``obs_spec`` (the layout the caller wants)
    a ``ZeldaPolicy`` checkpoint built for a smaller layout comes back widened to it (``model.widen_policy``: new
    inputs start at zero); compare ``network.config.obs_spec`` with the checkpoint's to tell.  Other architectures
    are not widened (a different layout raises)."""
    from .model import policy_spec, weights_overwritten, widen_policy  # pylint: disable=import-outside-toplevel
    from . import nets  # pylint: disable=import-outside-toplevel
    checkpoint = load_checkpoint(path, check_schema)
    with weights_overwritten():     # load_state_dict is strict: it replaces every weight or raises
        network = nets.build(checkpoint['model_config'])
    network.load_state_dict(checkpoint['state_dict'])
    if nets.arch_of(checkpoint['model_config']) != nets.ZELDA:
        if obs_spec is not None and obs_spec != network.config.obs_spec:
            raise SchemaMismatchError(f"{path}: a {nets.arch_of(checkpoint['model_config'])} network can't be "
                                      "widened to another observation layout")
        return network, checkpoint
    if obs_spec is not None and policy_spec(obs_spec) != network.config.obs_spec:
        network = widen_policy(network, obs_spec)
    return network, checkpoint


def list_runs(specialist: str, root=None) -> list[str]:
    """Run ids that have a checkpoint, oldest first."""
    base = models_root(root) / specialist
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir() if (p / CHECKPOINT_NAME).is_file())


def promote(specialist: str, run_id: str, root=None, act: Optional[str] = None, route: Optional[str] = None,
            late: bool = False, room: Optional[str] = None) -> Path:
    """Marks run_id as the specialist's promoted model (``<models>/<specialist>/promoted`` holds the id; with ``route``,
    phase X, ``promoted.<route>``: that route's run, over ``promoted`` there; with ``late`` too, ``late.<route>``: the
    run of the family's key on the route's steps from its ``own_models_until`` on, over ``promoted`` there, round 38;
    with ``room`` too, ``room.<route>.<room>``: the run of that room alone on every step of the route, over the
    family's other keys there, 2.0.3.0, ``room_policy``); ``act`` also sets how the run acts (``set_act_mode``)."""
    if route is not None and route not in native_routes():
        raise ValueError(f"unknown route {route!r} (routes.yaml has {native_routes()})")
    if late and (route is None or own_models_until(route) is None):
        raise ValueError(f"a late run plays a route's steps from its own_models_until on: route {route} has none "
                         "(without own_models_until a route's run is promoted.<route>, --route alone)")
    if room is not None:
        if route is None or late:
            raise ValueError("a room slot's run names its route and no late part (--route ROUTE --room ROOM)")
        room = store.parse_room(room)
        check_room(specialist, route, room)
    ckpt = checkpoint_path(specialist, run_id, root)
    if not ckpt.is_file():
        raise FileNotFoundError(f"No checkpoint for {specialist}/{run_id}: {ckpt}")
    load_checkpoint(ckpt)
    if act is not None:
        set_act_mode(ckpt, act)
    pointer = (room_pointer(specialist, root, route, room) if room is not None else
               late_pointer(specialist, root, route) if late else promoted_pointer(specialist, root, route))
    tmp = pointer.with_name(f'.{pointer.name}.{os.getpid()}.tmp')
    tmp.write_text(run_id + '\n', encoding='utf-8')
    os.replace(tmp, pointer)
    return pointer


def eval_mode(result: dict) -> Optional[str]:
    """The act mode an evaluation result was measured in (``act``, else the ``deterministic`` flag of results
    written before act modes had rules)."""
    try:
        return parse_act(result['act'])
    except (KeyError, TypeError, ValueError):
        pass
    deterministic = result.get('deterministic')
    return None if deterministic is None else ('argmax' if deterministic else 'sample')


def act_mode(checkpoint) -> str:
    """How the model in ``checkpoint`` (file or run dir) acts: its run dir's ``act`` when that was set for these
    weights (its sha1 matches ``ckpt.pt``), else ``DEFAULT_ACT`` (a warning says why when an ``act`` file exists)."""
    ckpt = _resolve(checkpoint)
    path = ckpt.parent / ACT_NAME
    if not path.is_file():
        return DEFAULT_ACT
    fields = path.read_text(encoding='utf-8').split()
    try:
        mode = parse_act(fields[0] if fields else '')
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None
    if len(fields) != 2:
        warnings.warn(f"{path}: act file without the checkpoint hash (old format); the model acts by {DEFAULT_ACT}",
                      stacklevel=2)
        return DEFAULT_ACT
    if fields[1] != checkpoint_sha1(ckpt):
        warnings.warn(f"{path}: act mode {mode!r} was set for other weights (sha1 {fields[1]}, {ckpt.name} is "
                      f"{checkpoint_sha1(ckpt)}); the model acts by {DEFAULT_ACT}", stacklevel=2)
        return DEFAULT_ACT
    return mode


def set_act_mode(checkpoint, mode: str) -> Path:
    """Sets how the model in ``checkpoint`` (file or run dir) acts, bound to the current ``ckpt.pt``'s sha1;
    returns the ``act`` file (written atomically).  An ``eval.json`` measured in the other mode is renamed to
    ``eval-<its mode>.json`` (an existing file of that name is kept as ``eval-<its mode>.replaced.json``), so
    ``eval.json`` stays the evaluation in the model's act mode."""
    mode = parse_act(mode)
    ckpt = _resolve(checkpoint)
    path = ckpt.parent / ACT_NAME
    tmp = path.with_name(f'.{ACT_NAME}.{os.getpid()}.tmp')
    tmp.write_text(f'{mode} {checkpoint_sha1(ckpt)}\n', encoding='utf-8')
    os.replace(tmp, path)
    evaluation = ckpt.parent / 'eval.json'
    if evaluation.is_file():
        try:
            old = eval_mode(json.loads(evaluation.read_text(encoding='utf-8')))
        except ValueError:
            old = None
        if old is not None and old != mode:
            target = evaluation.with_name(f'eval-{old}.json')
            if target.is_file():
                os.replace(target, target.with_name(f'eval-{old}.replaced.json'))
            os.replace(evaluation, target)
    return path


def promoted_pointer(specialist: str, root=None, route: Optional[str] = None) -> Path:
    """The file naming the specialist's promoted run: ``promoted``, or (phase X) for ``route`` its own
    ``promoted.<route>``, which overrides ``promoted`` on that route where it exists."""
    return models_root(root) / specialist / (PROMOTED_NAME if route is None else f'{PROMOTED_NAME}.{route}')


def promoted_run(specialist: str, root=None, route: Optional[str] = None) -> str:
    """The promoted run id: on ``route``, its ``promoted.<route>`` when there is one (phase X: a run promoted for one
    route only), else ``promoted`` (every route's).  Raises FileNotFoundError if none is promoted."""
    if route is not None and promoted_pointer(specialist, root, route).is_file():
        return promoted_pointer(specialist, root, route).read_text(encoding='utf-8').strip()
    pointer = promoted_pointer(specialist, root)
    if not pointer.is_file():
        raise FileNotFoundError(f"No promoted model for specialist '{specialist}' ({pointer})")
    return pointer.read_text(encoding='utf-8').strip()


def route_promotions(specialist: str, root=None) -> dict[str, str]:
    """Route -> run of every ``promoted.<route>`` of the specialist (phase X)."""
    return _route_pointers(specialist, root, PROMOTED_NAME)


def late_pointer(specialist: str, root, route: str) -> Path:
    """The file naming the run of the family's key on ``route``'s steps from its ``own_models_until`` on (round 38):
    ``late.<route>``, over ``promoted`` there (never ``promoted.*``: no reader of route runs mistakes it for one)."""
    return models_root(root) / specialist / f'{LATE_NAME}.{route}'


def late_promotions(specialist: str, root=None) -> dict[str, str]:
    """Route -> run of every ``late.<route>`` of the specialist (round 38)."""
    return _route_pointers(specialist, root, LATE_NAME)


def room_pointer(specialist: str, root, route: str, room: str) -> Path:
    """The file naming the run of a room slot (2.0.3.0, ``room_policy``): ``room.<route>.<room>`` (``room`` in the
    owner's notation, ``store.parse_room``), over the family's other pointers in that room on that route."""
    return models_root(root) / specialist / f'{ROOM_NAME}.{route}.{room}'


def room_promotions(specialist: str, root=None, route: Optional[str] = None) -> dict[str, str]:
    """Room (``7x0d``) -> run of every ``room.<route>.<room>`` of the specialist on ``route`` (2.0.3.0); none
    without a route."""
    return {} if route is None else _route_pointers(specialist, root, f'{ROOM_NAME}.{route}')


def _route_pointers(specialist: str, root, name: str) -> dict[str, str]:
    base = models_root(root) / specialist
    prefix = f'{name}.'
    if not base.is_dir():
        return {}
    return {p.name[len(prefix):]: p.read_text(encoding='utf-8').strip()
            for p in sorted(base.iterdir()) if p.name.startswith(prefix) and p.suffix != '.tmp' and p.is_file()}


def promoted_checkpoint(specialist: str, root=None, route: Optional[str] = None) -> Path:
    """Path of the promoted run's ``ckpt.pt`` (on ``route``: ``promoted_run``)."""
    path = checkpoint_path(specialist, promoted_run(specialist, root, route), root)
    if not path.is_file():
        raise FileNotFoundError(f"Promoted run for '{specialist}' has no checkpoint: {path}")
    return path


# Round 32: which run plays a route step.  The step's policy key is the engine's (``zelda::GameMap::step_policy``,
# ``_native.step_policy``): ``family@route`` before the route's ``own_models_until`` step (routes.yaml), else
# ``family``.  ``policy_run`` turns a key into the run that plays it; every tool that plays goes through the two.
POLICY_ROUTE_SEP = '@'      # zelda::game_map::POLICY_ROUTE_SEP


def route_policy(family: str, route: str) -> str:
    """The policy key of ``family``'s run for ``route``'s own part (``darknut@d3first``)."""
    return f'{family}{POLICY_ROUTE_SEP}{route}'


def split_policy(key: str) -> tuple[str, Optional[str]]:
    """A policy key's family and, for a route part's or a room slot's key, its route (``store.split_room``)."""
    family, sep, route = store.split_room(key)[0].partition(POLICY_ROUTE_SEP)
    return family, (route if sep else None)


# 2.0.3.0 (the owner, Dec 7): a room slot, one room of a family on one route played by a run of its own over the
# family's other keys there, whichever order a team spec names them in (``zelda::game_map::room_policy``: the chain
# picks the room's key before the step's).  Its key is the route part's with the room in the owner's notation
# (``store.parse_room``): ``wallmaster@d3first[7x0d]``.
def room_policy(family: str, route: str, room: str) -> str:
    """The policy key of ``family``'s room slot for ``room`` (any notation ``store.parse_room`` reads) on ``route``:
    ``wallmaster@d3first[7x0d]``."""
    return f'{route_policy(family, route)}{store.ROOM_OPEN}{store.parse_room(room)}{store.ROOM_CLOSE}'


def canonical_policy(key: str) -> str:
    """A policy key as the engine names it: a room slot's room in the owner's notation (``wallmaster@d3first[7:0x0d]``
    -> ``wallmaster@d3first[7x0d]``); any other key as it is."""
    family, route = split_policy(key)
    room = store.split_room(key)[1]
    return key if room is None or route is None else room_policy(family, route, room)


def room_steps(family: str, route: str, room: str) -> list[int]:
    """The steps of ``route`` on which ``family`` plays ``room`` (a room slot's, ``store.parse_room``)."""
    from ._native import route_steps  # pylint: disable=import-outside-toplevel
    if route not in native_routes():
        raise ValueError(f"unknown route {route!r} (routes.yaml has {native_routes()})")
    tag = store.parse_room(room)
    return [step['index'] for step in route_steps(route) if step['specialist'] == family and not step['in_cave']
            and store.room_tag(step['level'], step['room']) == tag]


def check_room(family: str, route: str, room: str):
    """ValueError unless ``family`` plays ``room`` on ``route`` (2.0.3.0: a room slot of a room the family does not
    play there would never play; missing is an error)."""
    if not room_steps(family, route, room):
        from ._native import route_steps  # pylint: disable=import-outside-toplevel
        rooms = sorted({store.room_tag(s['level'], s['room']) for s in route_steps(route)
                        if s['specialist'] == family and not s['in_cave']})
        raise ValueError(f"{family} plays no room {store.parse_room(room)} on route {route} (its rooms there: "
                         f"{', '.join(rooms) or 'none'}): a room slot names a room its family plays on its route")


def rooms_cover(family: str, route: str, rooms) -> bool:
    """Whether the room slots ``rooms`` (policy keys ``family@route[ROOM]``) play every step of ``family`` on
    ``route``: no step of it is in a cave or another room, so the family's own slots never play there (2.0.5.0:
    Wallmaster's two rooms, each a teacher of its own, leave ``wallmaster@d3first`` nothing to play)."""
    from ._native import route_steps  # pylint: disable=import-outside-toplevel
    tags = {store.parse_room(store.split_room(key)[1]) for key in rooms}
    steps = [step for step in route_steps(route) if step['specialist'] == family]
    return bool(steps) and all(not step['in_cave'] and store.room_tag(step['level'], step['room']) in tags
                               for step in steps)


def room_keys(family: str, root=None, route: Optional[str] = None) -> list[str]:
    """The room slots of ``family`` with a run on ``route`` (``room.<route>.<room>``), as policy keys."""
    return [room_policy(family, route, room) for room in room_promotions(family, root, route)]


def step_slot(step: dict, route: str, until: Optional[int], slots) -> str:
    """The team slot (``store.slot_key``) that plays route step ``step`` (one of ``_native.route_steps(route)``) for a
    team holding ``slots``, as ``policy_run`` resolves the step's key: its room slot, else its part (``family@route``
    before ``until``, the route's ``own_models_until``, ``family@route:late`` from it on; on a route without one
    ``family@route`` on every step), else the bare family."""
    family = step['specialist']
    if not step['in_cave']:
        room = room_policy(family, route, store.room_tag(step['level'], step['room']))
        if room in slots:
            return room
    part = route_policy(family, route) + (store.SLOT_LATE if until is not None and step['index'] >= until else '')
    return part if part in slots else family


def own_models_until(route: Optional[str]) -> Optional[int]:
    """The index of the step up to which ``route``'s own runs play (routes.yaml ``own_models_until``); None: a route
    whose own runs (``promoted.<route>``) play every step, no route, or a name routes.yaml lacks (a chain file's route
    read back by a tool that plays nothing)."""
    from ._native import own_models_until as native_until  # pylint: disable=import-outside-toplevel
    return None if route is None or route not in native_routes() else native_until(route)


def policy_run(key: str, root=None, route: Optional[str] = None) -> str:
    """The run that plays policy ``key`` on ``route``: for a room slot ``family@R[ROOM]`` its ``room.<R>.<ROOM>``
    (2.0.3.0); for ``family@R`` the family's ``promoted.<R>`` (a family with only a ``late.<R>``: its ``promoted``,
    which the late run does not replace before the cutoff); for a family on a route with ``own_models_until`` (its own
    runs play only before that step) its ``late.<route>`` (round 38: the route's later steps only) else its
    ``promoted``; on any other route ``promoted_run(family, root, route)`` (``promoted.<route>`` over ``promoted``).
    FileNotFoundError without one."""
    family, part = split_policy(key)
    room = store.split_room(key)[1]
    if room is not None:
        pointer = room_pointer(family, root, part, store.parse_room(room))
        if pointer.is_file():
            return pointer.read_text(encoding='utf-8').strip()
        raise FileNotFoundError(f"No run of '{family}' for room {room} on route {part} ({pointer})")
    if part is not None:
        pointer = promoted_pointer(family, root, part)
        if pointer.is_file():
            return pointer.read_text(encoding='utf-8').strip()
        if late_pointer(family, root, part).is_file():
            return promoted_run(family, root)
        raise FileNotFoundError(f"No run of '{family}' promoted for route {part} ({pointer})")
    if own_models_until(route) is None:
        return promoted_run(family, root, route)
    late = late_pointer(family, root, route)
    return late.read_text(encoding='utf-8').strip() if late.is_file() else promoted_run(family, root)


def policy_checkpoint(key: str, root=None, route: Optional[str] = None) -> Path:
    """Path of the ``ckpt.pt`` of the run that plays policy ``key`` on ``route`` (``policy_run``)."""
    family, _ = split_policy(key)
    path = checkpoint_path(family, policy_run(key, root, route), root)
    if not path.is_file():
        raise FileNotFoundError(f"The run of '{key}' has no checkpoint: {path}")
    return path


def route_part_key(family: str, root=None, route: Optional[str] = None) -> Optional[str]:
    """``family@route`` when ``route`` has ``own_models_until`` and the family a run promoted for it, or a late one
    (a second policy plays the family's rooms before that step: the route's run, else ``promoted``), else None."""
    if own_models_until(route) is None or not (promoted_pointer(family, root, route).is_file()
                                               or late_pointer(family, root, route).is_file()):
        return None
    return route_policy(family, route)


def main(argv=None):
    """``list`` / ``promote`` subcommands."""
    parser = argparse.ArgumentParser(prog='python -m triforce.registry')
    parser.add_argument('--models-dir', default=None)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list').add_argument('specialist')
    promote_parser = sub.add_parser('promote')
    promote_parser.add_argument('specialist')
    promote_parser.add_argument('run_id')
    promote_parser.add_argument('--act', type=act_argument(allow_model=False), default=None,
                                help=f"also set how the run acts ({ACT_HELP})")
    promote_parser.add_argument('--route', default=None,
                                help="promote the run for this route only (promoted.<route>, over promoted there)")
    promote_parser.add_argument('--late', action='store_true',
                                help="with --route on a route with own_models_until: the run of the family's key on "
                                     "the route's steps from that one on (late.<route>, over promoted there)")
    promote_parser.add_argument('--room', default=None,
                                help="with --route: the run of this room alone (7x0d or 7:0x0d) on every step of the "
                                     "route (room.<route>.<room>, over the family's other runs there)")
    args = parser.parse_args(argv)

    if args.command == 'list':
        try:
            current = promoted_run(args.specialist, args.models_dir)
        except FileNotFoundError:
            current = None
        routes = route_promotions(args.specialist, args.models_dir)
        late = late_promotions(args.specialist, args.models_dir)
        rooms = {f'{route}[{room}]': run for route in native_routes()
                 for room, run in room_promotions(args.specialist, args.models_dir, route).items()}
        for run_id in list_runs(args.specialist, args.models_dir):
            path = checkpoint_path(args.specialist, run_id, args.models_dir)
            ckpt = _torch_load(path)
            mark = '*' if run_id == current else ' '
            success = ckpt.get('metrics', {}).get('success_rate')
            only = [route for route, run in routes.items() if run == run_id]
            later = [route for route, run in late.items() if run == run_id]
            room = [where for where, run in rooms.items() if run == run_id]
            print(f"{mark} {run_id}  iterations={ckpt.get('iterations')} steps={ckpt.get('steps')} "
                  f"success_rate={success} act={act_mode(path)}"
                  + (f" promoted on {','.join(only)}" if only else '')
                  + (f" late on {','.join(later)}" if later else '')
                  + (f" room slot on {','.join(room)}" if room else ''))
    else:
        print(promote(args.specialist, args.run_id, args.models_dir, args.act, args.route, args.late, args.room))


if __name__ == '__main__':
    main()

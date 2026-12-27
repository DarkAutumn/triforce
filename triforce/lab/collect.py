"""Rollouts over several families at once, and their teachers (docs/lab.md "Several families", "Teachers").

``Family``: one member of a training set: its policy key (``zol``, or ``zol@d3first`` for a route's own run), its
task (the family's yaml: rooms, start states, hp and item randomisation, masks, rewards, max_steps) and its share of
the envs.  ``MultiCollector`` gives every family its own ``EnvPool`` (``TrainTask``) and ``ppo.Collector`` and rolls
them out together; the PPO learner sees one ``BufferSet``, whose rows carry their family and, with ``Teachers``,
the teacher's joint log-probs and value.  ``shares``: envs per family (fixed for a run); ``NeedSampler`` turns the
rows each family's rollout takes (decisions an env) by its need, from the run's own episodes, between iterations.
"""

import fnmatch
import json
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from .. import _native, lineage, paths, registry, store
from ..actions import JOINT_SIZE
from ..inputs import (MissingInput, check_curriculum, check_harvested, check_route_tables, check_start_states,
                      declaration, harvested_gaps, phase_share, phase_tracks, seed_phase_tracks, seed_tracks,
                      small_harvested_entries, track_starts, untracked)
from ..lean import GRID_ROW, GRID_TABLE, once_each, take_rows, with_grids
from ..paths import SPECIALISTS_DIR
from ..metrics import RolloutMetrics
from ..ppo import Collector, check_discount
from ..rollout_buffer import compute_returns_together
from ..specialist import SpecialistConfig, load_specialist

CHUNK = 4096
_ROD = _native.LINK_FEATURES.index('rod')


@dataclass
class Family:
    """A member of a training set (the module docstring)."""
    key: str
    config: SpecialistConfig
    envs: int = 1
    yaml: str = ''          # the task: a yaml path, or a family name (its own yaml)

    @property
    def family(self) -> str:
        return registry.split_policy(self.key)[0]


def task_yaml(key: str) -> str:
    """The task of policy ``key``: a route part's own yaml (``specialists/<route>/<family>.yaml``, the wood-sword
    runs' recipe) when there is one, else the family's."""
    family, route = registry.split_policy(key)
    if route is not None and (SPECIALISTS_DIR / route / f'{family}.yaml').is_file():
        return str(SPECIALISTS_DIR / route / f'{family}.yaml')
    return family


def route_only(config: SpecialistConfig, route: str, states_dir=None, tracks_dir=None) -> SpecialistConfig:
    """``config`` on ``route``'s states alone (``state_routes: [route]``: its start-state globs and its harvested
    starts in the route's namespace, ``<route>_<name>``): the globs no state of the route matches (rooms the route
    never plays) are dropped, and the curriculum keeps the tracks a training draws (``inputs.seed_tracks``: explored
    from one of the states it keeps, 2.0.3.0, the owner, Dec 4: "tracks that are no seed of the task are filtered
    out"; a folder of links, ``<tracks_dir>/<route>/<family>``, default ``<checkout>/target/route-tracks``; none: no
    curriculum), but not those explored from a seed state the task declares to train without a track
    (``curriculum.untracked``: 2.0.3.0, goriya's staged-kill track of 7x49 from S, ``d3first_7_49s_0~k4``, under the
    owner's "staged kills are off").  The tracks come from the yaml's ``curriculum.trajectories``, else the family's
    folder of ``paths.data_dir('trajectories')`` (this checkout's ``trajectories/`` while it has one, else the store's
    current snapshot).  With phase tracks in the folder (2.0.4.0, T4) the route's are linked too, whatever the task's
    share (the folder is shared); a seed's phase track alone keeps the curriculum on while the task draws them
    (``inputs.seed_phase_tracks``: an untracked door's too)."""
    folder = Path(states_dir or _native.paths()['states_dir'])
    prefix = f'{route}_'
    names = [p.stem[len(prefix):] for p in folder.glob(f'{prefix}*.state')]
    kept = [g for g in config.start_states if fnmatch.filter(names, g)]
    if not kept:
        raise SystemExit(f"{config.name}: no start state of route {route} matches {config.start_states}")
    left_out = plain_way_only(config, route, names)
    if left_out:
        # A glob that matched a plain-way-only state becomes the names it keeps.
        kept = [n for g in kept for n in ([g] if not set(fnmatch.filter(names, g)) & set(left_out)
                                          else sorted(set(fnmatch.filter(names, g)) - set(left_out)))]
        print(f"[lab] {config.name}: clips on in every episode (clips.off_share 0): {len(left_out)} seed states the "
              f"route enters only on its plain way are left out: {', '.join(left_out)}", flush=True)
        if not kept:
            raise SystemExit(f"{config.name}: every start state of route {route} is on a plain way: {left_out}")
    config = config.replace(state_routes=[route], start_states=kept)
    if not config.curriculum.enabled:
        return config
    source = Path(config.curriculum.trajectories or paths.data_dir('trajectories') / config.name)
    declared = untracked(config)
    if not seed_tracks(config, source, states_dir) and not seed_phase_tracks(config, source, states_dir):
        # No track of the route: a curriculum of none only when the task declares every one of its states untracked
        # and draws no phase start (2.0.4.0, T4: a seed's phase track keeps it on, an untracked seed's too).
        seeds = [Path(p).stem for p in config.resolve_start_states(states_dir)]
        undeclared = [s for s in seeds if not any(fnmatch.fnmatchcase(s, g) for g in declared)]
        if undeclared:
            raise SystemExit(f"{config.name}: the curriculum is on and {source} holds no track of route {route}'s "
                             f"states; explore them, or add to the task's curriculum.untracked: "
                             f"{declaration(undeclared, seeds)}")
        if phase_share(config) > 0:
            raise SystemExit(f"{config.name}: curriculum.phase_starts is {phase_share(config)} and {source} holds no "
                             f"phase track of route {route}'s seed states (scripts/phase_starts.py)")
        return config.replace(curriculum={'enabled': False})
    # Every track of the route and every phase track of it, whatever this task's seeds and its phase share
    # (FableRules82 P2, FableT4: the folder is shared by every run of the family in this checkout, and a link only this
    # task kept was pruned by a run with other seeds or another share, under the other's live curriculum); the native
    # `Curriculum::of_seeds` keeps the task's own, the phase tracks only at a share above 0.
    tracks = sorted(source / track for track, start in {**track_starts(source), **phase_tracks(source)}.items()
                    if start.startswith(prefix))
    out = Path(tracks_dir or paths.scratch('route-tracks')).resolve() / route / config.name
    out.mkdir(parents=True, exist_ok=True)
    # The folder is exactly the route's tracks of today's source: a link of a track gone from it is removed, one that
    # points elsewhere (an earlier snapshot) is pointed again.
    wanted = {track.name: track.resolve() for track in tracks}
    for link in out.iterdir():
        if link.is_symlink() and (link.name not in wanted or link.resolve() != wanted[link.name]):
            link.unlink(missing_ok=True)
    for name, target in wanted.items():
        if not (out / name).is_symlink():
            try:
                (out / name).symlink_to(target)
            except FileExistsError:     # another run of this checkout made it meanwhile
                pass
    # The task's other curriculum settings (fraction, threshold, the untracked declaration) stay.
    return config.replace(curriculum={**config.to_dict()['curriculum'], 'enabled': True, 'trajectories': str(out)})


def plain_way_only(config: SpecialistConfig, route: str, names: list[str]) -> list[str]:
    """The seed states of ``names`` (the route's, without its namespace) a task with clips on in every episode
    (``clips.off_share`` 0: the owner, Nov 24, 2.0.1.0 trains with clips on) never trains: those whose route steps
    (by room, side and visit) are all on a stretch's plain way, so the start fixes the clips switch off (4:0x20 from S,
    4:0x30 from E, 4:0x21 from W). Only of the task's own globs; none for a task that trains clips off."""
    if config.clips.off_share > 0:
        return []
    ways = {}
    for step in _native.route_steps(route):
        key = (step['level'], step['room'], step['in_cave'], step['entry'], step['visit'])
        ways.setdefault(key, set()).add(step['way'])
    matched = sorted({n for g in config.start_states for n in fnmatch.filter(names, g)})
    return [n for n in matched if ways.get(_native.state_name(n)) == {'plain'}]


def room_task(config: SpecialistConfig, key: str, keys, states_dir=None) -> SpecialistConfig:
    """2.0.3.0 (the room slot, ``registry.room_policy``): a room slot's key (``wallmaster@d3first[7x0d]``) plays its
    room alone, and a key of the same family on that route (or its bare key) the family's other rooms when a room's
    key is among ``keys``, so each room's rows are its own teacher's (``Teachers``) and the room slot's teacher acts
    in its room (``--actor teacher``).  ``config`` (the key's task, after ``route_only``) keeps those rooms (``rooms``,
    and with them its harvested arrivals: 2.0.6.0, ``env::start_states::harvested_file_drawn``) and their start states
    (a glob over a kept and a dropped room becomes its kept states' names); its demonstrations stay the task's (the
    7x0d teacher has always cloned 1x45's too); the curriculum is off where the task declares every kept seed
    untracked, and draws no phase starts where every phase track the task draws is in another key's rooms (8x3e's
    ``open-wall`` starts are no start of ``darknut@d3first[5x05]``).  Any other key's task as it is."""
    family, route = registry.split_policy(key)
    room = store.split_room(key)[1]
    own = None if room is None else store.parse_room(room)
    claimed = {store.parse_room(store.split_room(k)[1]) for k in keys if store.split_room(k)[1] is not None
               and registry.split_policy(k)[0] == family and route in (None, registry.split_policy(k)[1])}
    if own is None and not claimed:
        return config

    def keep(level: int, value: int, cave: bool) -> bool:
        """A cave has no room slot: never a room key's, never claimed from its family's key."""
        if cave:
            return own is None
        tag = store.room_tag(level, value)
        return tag == own if own is not None else tag not in claimed
    rooms = [r for r in config.rooms if keep(*r)]
    if room is not None and not rooms:
        raise SystemExit(f"{key}: {config.name}'s task plays no room {room} (its rooms: "
                         f"{', '.join(store.room_tag(r[0], r[1]) for r in config.rooms)})")
    if not rooms:
        raise SystemExit(f"{key}: every room of {config.name}'s task is another key's ({sorted(claimed)})")
    folder = Path(states_dir or _native.paths()['states_dir'])

    def kept_state(path) -> bool:
        parsed = _native.state_name(Path(path).stem)
        if parsed is None:
            raise SystemExit(f"{key}: start state {Path(path).stem} names no room, so it can't go to a room's key")
        return keep(parsed[0], parsed[1], bool(parsed[2]))
    kept = []
    for glob in config.start_states:
        found = config.replace(start_states=[glob]).resolve_start_states(folder)
        if found and all(kept_state(p) for p in found):
            kept.append(glob)
        else:
            kept += sorted(Path(p).stem for p in found if kept_state(p))
    if not kept:
        raise SystemExit(f"{key}: no start state of {config.name}'s task is in its rooms "
                         f"({', '.join(store.room_tag(r[0], r[1]) for r in rooms)})")
    whole = config
    config = config.replace(rooms=[f"({r[0]}, {r[1]:#04x}{', cave' if r[2] else ''})" for r in rooms],
                            start_states=kept)
    seeds = [Path(p).stem for p in config.resolve_start_states(folder)]
    if not config.curriculum.enabled:
        return config
    share, source = phase_share(config), config.curriculum.trajectories or paths.data_dir('trajectories') / config.name
    # Every kept seed untracked: no curriculum, unless the task draws phase starts (2.0.4.0, T4: 7x0d's room slot,
    # `wallmaster@d3first[7x0d]`), which then need a phase track of a kept seed.
    if all(any(fnmatch.fnmatchcase(s, g) for g in untracked(config)) for s in seeds):
        if share <= 0:
            return config.replace(curriculum={'enabled': False})
        if not seed_phase_tracks(config, source, folder):
            raise SystemExit(f"{key}: curriculum.phase_starts is {share} and {source} holds no phase "
                             f"track of its rooms' seed states")
    elif share > 0 and not seed_phase_tracks(config, source, folder) and seed_phase_tracks(whole, source, folder):
        print(f"[lab] {key}: no phase starts (curriculum.phase_starts {share}): they are all of another key's rooms",
              flush=True)
        curriculum = config.to_dict()['curriculum']
        config = config.replace(curriculum={k: v for k, v in curriculum.items() if k not in ('phase_starts', 'phase_kinds')})
    return config


DATA_OPTION_KINDS = ('harvested', 'trajectories', 'demos')


def data_options(items) -> dict:
    """``--data KIND=NAME`` items (``triforce train``'s, and ``demos``): kind -> store snapshot name, each one there."""
    names = {}
    for item in items or ():
        kind, sep, name = item.partition('=')
        if not sep or kind not in DATA_OPTION_KINDS or not name:
            raise SystemExit(f"--data {item}: KIND=NAME with KIND one of {', '.join(DATA_OPTION_KINDS)}")
        try:
            paths.data(kind, name)
        except paths.MissingError as error:
            raise SystemExit(f"--data {item}: {error}") from None
        names[kind] = name
    return names


def with_data(config: SpecialistConfig, data: dict) -> SpecialistConfig:
    """``config`` reading the snapshots ``data`` names (``data_options``; 2.0.4.0, as ``triforce train --data``): the
    harvested one as its ``harvested_snapshot`` (a task naming another, or a folder of its own, is refused), the
    trajectories one as its curriculum's ``<snapshot>/<family>`` unless the task names a folder of its own. The task
    then says what it read (the manifest's task and data); without ``data`` the folders are the checkout's or the
    store's current ones, as before. A named demos snapshot is the folder of the task's ``demos.files``
    (``demos_folder``, given to ``inputs.task_demos``: a task names its files relative to the folder)."""
    if data.get('harvested'):
        named = config.harvested_snapshot
        if config.harvested_states or (named is not None and named != data['harvested']):
            raise SystemExit(f"--data harvested={data['harvested']}: {config.name} names "
                             f"{'harvested_states ' + config.harvested_states if config.harvested_states else named}")
        config = config.replace(harvested_snapshot=data['harvested'])
    if data.get('trajectories') and config.curriculum.enabled and not config.curriculum.trajectories:
        config = config.replace(curriculum={**config.to_dict()['curriculum'],
                                            'trajectories': str(paths.data('trajectories', data['trajectories'])
                                                                / config.name)})
    return config


def demos_folder(data: dict) -> Optional[Path]:
    """The folder the tasks' ``demos.files`` are read from: ``--data demos=NAME``'s snapshot, else None (the demos
    data folder, ``paths.data_dir('demos')``)."""
    return paths.data('demos', data['demos']) if data.get('demos') else None


def parse_families(items, parallel: int, shares: Optional[dict] = None, state_route: Optional[str] = None,
                   curriculum: bool = True, states_dir=None, tracks_dir=None, others=(), data=None) -> list[Family]:
    """``key[=yaml]`` items (a key's task: the given yaml, else ``task_yaml``) with ``parallel`` envs split by
    ``shares`` (key -> weight; default equal), every family at least one; with ``data`` (``data_options``) reading
    those snapshots (``with_data``); with ``state_route``, each task on that route's states alone (``route_only``, its
    links under ``tracks_dir``); a room slot's key and its family's on their rooms (``room_task``: the items' keys and
    ``others``, keys trained or recorded beside them).  Every input a task declares is checked (``triforce.inputs``:
    its start-state globs and harvested states under ``states_dir``, with ``curriculum`` its tracks); a missing one
    stops the run."""
    families = []
    try:
        named = [registry.canonical_policy(item.partition('=')[0]) for item in items]
        beside = named + [registry.canonical_policy(key) for key in others]
    except ValueError as error:
        raise SystemExit(str(error)) from None
    for key, item in zip(named, items):
        path = item.partition('=')[2]
        config = with_data(load_specialist(path or task_yaml(key)), data or {})
        try:
            check_start_states(config, states_dir)
            # First: `route_only` asks for the route's tracks, which a route without its table has none of either.
            check_route_tables(config.replace(state_routes=[state_route]) if state_route else config, states_dir)
            if state_route:
                config = route_only(config, state_route, states_dir, tracks_dir)
            config = room_task(config, key, beside, states_dir)
            found = check_harvested(config, states_dir)
            small = small_harvested_entries(found)
            if small:
                print(f"[lab] {key}: harvested room entries under {_native.MIN_HARVESTED_ENTRY} states are not drawn: "
                      + ', '.join(f'{stem} ({n})' for stem, n in small.items()), flush=True)
            gaps = harvested_gaps(config, found, states_dir)
            if gaps:
                print(f"[lab] WARNING {key}: {len(gaps)} seed door(s) get no harvested start (every reset there from "
                      f"the seed state; the run's manifest data.harvested.gaps): "
                      + ', '.join(f'{stem} ({n})' for stem, n in gaps.items()), flush=True)
            if curriculum and config.curriculum.enabled:
                check_curriculum(config, config.curriculum.trajectories or paths.data_dir('trajectories') / config.name,
                                 states_dir)
        except MissingInput as error:
            raise SystemExit(f"{key}: {error}" if key.split('@')[0] != config.name else str(error)) from None
        families.append(Family(key, config, yaml=path or task_yaml(key)))
    keys = [f.key for f in families]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"a family is named twice: {keys}")
    if parallel < len(families):
        raise SystemExit(f"--parallel {parallel} is less than one env a family ({len(families)})")
    weights = [float((shares or {}).get(f.key, 1.0)) for f in families]
    total = sum(weights)
    envs = [max(1, int(parallel * w / total)) for w in weights]
    while sum(envs) < parallel:
        envs[max(range(len(envs)), key=lambda i: weights[i] * parallel / total - envs[i])] += 1
    while sum(envs) > parallel:
        envs[max(range(len(envs)), key=lambda i: envs[i])] -= 1
    for family, count in zip(families, envs):
        family.envs = count
    return families


def check_room_slots(keys, root=None, given=(), route: Optional[str] = None):
    """2.0.3.0: SystemExit when a key's teacher is the team in use's (not in ``given``) and the team plays one of its
    family's rooms on the key's route (a bare key without ``route``: on any route, its states not being held to one)
    by a room slot (``registry.room_keys``) that ``keys`` lack: that room's rows would be labelled, and played, by the
    family's teacher instead of the room's."""
    for key in keys:
        family, part = registry.split_policy(key)
        if key in given or store.split_room(key)[1] is not None:
            continue
        routes = [part or route] if (part or route) is not None else _native.routes()
        lacking = [k for r in routes for k in registry.room_keys(family, root, r) if k not in keys]
        if lacking:
            raise SystemExit(f"{key}: the team in use plays {', '.join(lacking)} by a room slot of its own; add "
                             f"{'that key' if len(lacking) == 1 else 'those keys'} (each room's rows are its own "
                             f"teacher's), or name {key}'s teacher")


def teacher_paths(keys, root=None, checkpoints: Optional[dict] = None, route: Optional[str] = None) -> dict:
    """Each key's teacher checkpoint (``Teachers``): the given one, else ``registry.policy_checkpoint(key, root,
    route)`` (a room slot's key: the team's run of that room; a key whose family has a room slot in the team must
    come with the room's key, ``check_room_slots``).  A given key that is none of ``keys`` would never teach: refused
    (Scope88: missing is an error)."""
    given = {registry.canonical_policy(key): path for key, path in (checkpoints or {}).items()}
    unknown = sorted(set(given) - set(keys))
    if unknown:
        raise SystemExit(f"teacher(s) for {', '.join(unknown)}: no such key among {', '.join(keys)}; a teacher names "
                         "one of the keys recorded or trained")
    check_room_slots(keys, root, given, route)
    return {key: given.get(key) or registry.policy_checkpoint(key, root, route) for key in keys}


class Teachers:
    """Each family's teacher (the network that plays its rooms today: ``registry.policy_checkpoint(key, root,
    route)``, on ``route`` a family's ``late.<route>`` over its ``promoted``, a room slot's key its room's run, or the
    given checkpoints; ``teacher_paths``), on ``device``, labelling rows in batches: joint log-probs ``[n, 352]`` and
    values.  ``weights``: key -> the weight of its rows' teacher term (default 1; 0: no teacher term for that key).
    ``configs``: key -> the task its teacher plays and labels (``registry.check_split``: a family with the split swing
    on refuses a teacher that never learned it; ``wandless``: the magic wand's refusal, by row)."""

    def __init__(self, keys, device, root=None, checkpoints: Optional[dict] = None,
                 weights: Optional[dict] = None, route: Optional[str] = None, configs: Optional[dict] = None):
        # pylint: disable=too-many-arguments, too-many-positional-arguments
        self.device = torch.device(device)
        self.weights = {key: float((weights or {}).get(key, 1.0)) for key in keys}
        self.networks: dict[str, torch.nn.Module] = {}
        self.paths: dict[str, str] = {}
        # Each teacher as run.json names it (round 40, `lineage.identity`: family, run, iterations, SHA-1).
        self.identities: dict[str, dict] = {}
        # Keys whose task offers the magic wand and whose teacher never learned it (an any% network, shared where the
        # two routes play a door with the same kit): it labels, and only rows where Link doesn't hold the rod yet.
        self.wandless: set[str] = set()
        loaded: dict[str, tuple] = {}
        saves: dict[str, dict] = {}
        chosen = teacher_paths(keys, root, checkpoints, route)
        for key in keys:
            path = chosen[key]
            real = str(Path(path).resolve())
            if real not in loaded:
                network, saves[real] = registry.load_model(path)
                loaded[real] = network.to(self.device).eval(), lineage.identity(saves[real], path)
            if configs and key in configs:
                registry.check_split(saves[real], path, [configs[key]])
                if registry.wand_on(configs[key]) and not registry.reads_wand(saves[real]):
                    self.wandless.add(key)
                else:
                    registry.check_forms(saves[real], path, [configs[key]])
            self.networks[key], self.identities[key] = loaded[real]
            self.paths[key] = str(path)
        self._native: dict[str, object] = {}

    def native(self, key: str):
        """The teacher of ``key`` as a pool policy (teacher-acting rollouts)."""
        if key in self.wandless:
            raise registry.SchemaMismatchError(f"{key}: {self.paths[key]} can't play a task with items: {{wand: true}}")
        if key not in self._native:
            self._native[key] = self.networks[key].to_native()
        return self._native[key]

    @torch.no_grad()
    def label(self, key: str, obs: dict, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(joint log-probs ``[n, J]``, values ``[n]``) of ``key``'s teacher on the rows, where the rows are (host
        memory, or the lean update's copy on the device); a lab network's from one forward a chunk
        (``LabNet.joint_and_value``, Perf56)."""
        network = self.networks[key]
        joints, values = [], []
        for begin in range(0, masks.shape[0], CHUNK):
            rows = slice(begin, begin + CHUNK)
            part = {k: v.to(self.device) for k, v in take_rows(obs, rows).items()}
            if getattr(network, 'lean', 0) < 2:
                part = with_grids(part)
            mask = masks[rows].to(self.device)
            if key in self.wandless and bool((part['link'][:, _ROD] > 0).any()):
                raise ValueError(f"{key}: a row where Link holds the magic rod, labelled by {self.paths[key]}, which never "
                                 "learned it: its odds would teach the student never to use the wand, and its weights "
                                 "behind the rod are random. Leave that door to a teacher of the 100% route")
            if hasattr(network, 'joint_and_value'):
                joint, value = network.joint_and_value(part, mask)
            else:
                joint, value = network.joint_log_probs(part, mask), network.get_value(part)
            joints.append(joint.to(masks.device))
            values.append(value.to(masks.device))
        return torch.cat(joints), torch.cat(values)

    def label_weighted(self, keys: list[str], buffers: list) -> Optional[list]:
        """``label`` of each key's uploaded buffer, for the lean update: a key whose weight is 0 has no term, so its
        teacher does not run (its rows: no legal action, which ``ppo.joint_kl`` counts as 0). None when none runs."""
        if not any(self.weights[key] for key in keys):
            return None
        labels = []
        for key, buffer in zip(keys, buffers):
            masks = buffer.card['masks']
            labels.append(self.label(key, buffer.card['obs'], masks) if self.weights[key] else (
                torch.full((len(masks), JOINT_SIZE), -torch.inf, device=masks.device),
                torch.zeros(len(masks), device=masks.device)))
        return labels


class BufferSet:
    """The families' readied rollout buffers as one batch (``PPO.optimize`` reads ``flatten``).
    ``reward_abs_max``: the largest of the buffers' (``RolloutBuffer.reward_abs_max``)."""

    def __init__(self, keys: list[str], buffers: list, labels: Optional[list] = None,
                 weights: Optional[list] = None):
        self.keys = keys
        self.buffers = buffers
        self.labels = labels
        self.rows = sum(b.rows for b in buffers)
        self.reward_abs_max = max(b.reward_abs_max for b in buffers)
        self.family = torch.cat([torch.full((b.rows,), i, dtype=torch.int64) for i, b in enumerate(buffers)])
        self.weight = None      # teacher term weight per row; None: 1 everywhere
        if weights is not None and any(w != 1.0 for w in weights):
            self.weight = torch.tensor(weights, dtype=torch.float32)[self.family]

    @staticmethod
    def rows(buffer) -> tuple[dict, torch.Tensor]:
        """(observations, masks) of one buffer's stored steps, flat."""
        length = buffer.memory_length
        obs = {key: value[:, :length].reshape(-1, *value.shape[2:]) for key, value in buffer.observation.items()}
        return obs, buffer.masks[:, :length].reshape(-1, buffer.masks.shape[-1])

    def flatten(self, device) -> dict:
        parts = [b.flatten(device) for b in self.buffers]
        batch = {'obs': {key: parts[0]['obs'][key] if key == GRID_TABLE else torch.cat([p['obs'][key] for p in parts])
                         for key in parts[0]['obs']}}
        for key in parts[0]:
            if key == 'held_aux':
                batch[key] = {name: torch.cat([p[key][name] for p in parts]) for name in parts[0][key]}
            elif key != 'obs':
                batch[key] = torch.cat([p[key] for p in parts])
        batch['family'] = self.family.to(device)
        if self.labels is not None:
            batch['teacher_joint'] = torch.cat([joint for joint, _ in self.labels]).to(device)
            batch['teacher_value'] = torch.cat([value for _, value in self.labels]).to(device)
        if self.weight is not None:     # without labels too: the lean update, every weight 0 (``losses/teacher_kl`` 0)
            batch['teacher_weight'] = self.weight.to(device)
        return batch


class MultiCollector:
    """``ppo.Collector``'s interface over the families' pools (the module docstring).  ``actor``: 'student' (the
    network trained acts) or 'teacher' (each family's teacher acts; ``teachers`` needed).  ``spoil_aid``: the spoil
    aid, a teacher aid for stage 2's recordings and never the full model's (``docs/spoil-aid.md``): every decision
    with a live weapon bomb is judged (``EnvPool.rollout(spoil_aid=...)``), and with the teacher acting its vetoed
    draws are replaced ('act'; a student acting keeps its own, 'label'). ``hit_aid``: the hit aid's settings
    (docs/rust-actor.md "The hit aid"; ``{'aid': 'hits:K:S:R:A:N', 'plain': [(level, room, in_cave)]}``), a teacher aid
    for the same recordings: the family's teacher's likeliest actions are judged at every decision, whoever acts, and
    with the teacher acting a refused draw is replaced. ``lean``: the lean update's level
    (``triforce.lean``), ``reads`` the observation blocks the student and the teachers that run read, ``pinned`` the
    rollouts in page-locked memory, ``keep_aux`` the auxiliary outputs the recompute keeps for ``held_out`` (at level
    2)."""

    def __init__(self, families: list[Family], run_dir: Path, steps_per_env: int, gamma: float, lam: float, *,
                 seed: int, states_dir=None, curricula: Optional[dict] = None,
                 teachers: Optional[Teachers] = None, actor: str = 'student', tried: Optional[dict] = None,
                 chunk_length: int = 16, sampler: Optional['NeedSampler'] = None, spoil_aid: bool = False,
                 lean: int = 0, reads: frozenset = frozenset(), pinned: bool = False, keep_aux: tuple = (),
                 hit_aid: Optional[dict] = None):
        # pylint: disable=too-many-arguments
        if actor not in ('student', 'teacher') or (actor == 'teacher' and teachers is None):
            raise ValueError(f"actor {actor!r}: 'student', or 'teacher' with teachers")
        self.lean, self.reads, self.keep_aux = lean, reads, keep_aux
        if hit_aid is not None and teachers is None:
            raise ValueError('hit_aid judges the teachers\' labels: teachers needed')
        self.spoil_aid = ('act' if actor == 'teacher' else 'label') if spoil_aid else None
        self.hit_aid = None if hit_aid is None else {**hit_aid, 'act': actor == 'teacher'}
        self.families = families
        self.keys = [f.key for f in families]
        self.teachers = teachers
        self.actor = actor
        self.pools = []
        self.collectors = []
        check_discount(gamma)
        for i, family in enumerate(families):
            task_dir = Path(run_dir) / 'tasks' / family.key
            task_dir.mkdir(parents=True, exist_ok=True)
            task = _native.TrainTask(family.config, str(task_dir), curriculum=(curricula or {}).get(family.key),
                                     states_dir=None if states_dir is None else str(states_dir))
            pool = _native.EnvPool(task, num_envs=family.envs, threads=family.envs, seed=seed + 7919 * i)
            self.pools.append(pool)
            self.collectors.append(Collector(pool, steps_per_env, gamma, lam, budget=family.config.max_steps,
                                             tried=tried, chunk_length=chunk_length, spoil_aid=self.spoil_aid,
                                             pinned=pinned, hit_aid=self.hit_aid))
        self.steps_per_env = steps_per_env
        self.tried = tried
        self.chunk_length = chunk_length
        self.sampler = sampler
        self.num_envs = sum(f.envs for f in families)
        self.buffer: Optional[BufferSet] = None
        self.episodes: list = []
        self.by_family: dict[str, RolloutMetrics] = {}
        self.rollout_seconds = self.recompute_seconds = 0.0
        self._threads: list[threading.Thread] = []
        self._ended: list = []          # when each family's rollout thread ended (``take``'s barrier share)
        self._errors: list[BaseException] = []
        self._began = 0.0
        self._served: Optional[tuple] = None      # the network server's counters when the rollout started
        self.serve_stats: dict = {}

    @property
    def shares(self) -> dict[str, int]:
        """Envs per family (fixed for a run; ``NeedSampler`` changes the decisions an env instead)."""
        return {f.key: f.envs for f in self.families}

    def steps_for(self, network) -> dict[str, int]:
        """Decisions an env of each family in the next rollout: ``steps_per_env`` each, or by ``sampler``'s shares
        of the same total rows (a recurrent network's in whole sequences)."""
        if self.sampler is None:
            return {f.key: self.steps_per_env for f in self.families}
        unit = self.chunk_length if getattr(network, 'recurrent', False) else 1
        return self.sampler.steps({f.key: f.envs for f in self.families}, self.steps_per_env * self.num_envs, unit)

    def start(self, network):
        """Starts every family's rollout (each pool on its own thread, the GIL released while it steps)."""
        student = network.to_native() if self.actor == 'student' else None
        # Every family's policy before any pool starts (the review of Perf56): a teacher made a served copy now
        # (``Teachers.native``: a GPU copy on this thread) would otherwise meet the first family's pool asking, and
        # the server capturing its CUDA graphs, which no other GPU work may run beside.
        policies = [student if student is not None else self.teachers.native(f.key) for f in self.families]
        for collector, steps in zip(self.collectors, self.steps_for(network).values()):
            collector.resize(steps)
        self._errors = []
        self._began = time.time()
        self._served = self._server_counters()
        extra = {} if self.tried is None else {'tried': self.tried}
        if self.spoil_aid is not None:
            extra['spoil_aid'] = self.spoil_aid
        extras = [extra] * len(self.families)
        if self.hit_aid is not None:        # the student acting, the teacher says which actions to judge
            extras = [{**extra, 'hit_aid': {**self.hit_aid, 'teacher': None if student is None
                                            else self.teachers.native(f.key)}} for f in self.families]
        self._ended = [None] * len(self.collectors)

        def run(collector, index, policy, position):
            try:
                collector.pool.rollout([policy], collector._buffers[index].memory_length,  # pylint: disable=protected-access
                                       collector._views[index], **extras[position])  # pylint: disable=protected-access
            except BaseException as err:  # pylint: disable=broad-exception-caught
                self._errors.append(err)
            self._ended[position] = time.time()

        self._threads = []
        for position, (family, collector, policy) in enumerate(zip(self.families, self.collectors, policies)):
            thread = threading.Thread(target=run, args=(collector, collector._next, policy, position),  # pylint: disable=protected-access
                                      name=f'rollout-{family.key}', daemon=True)
            thread.start()
            self._threads.append(thread)

    def wait(self):
        for thread in self._threads:
            thread.join()
        self._threads = []
        if self._errors:
            raise self._errors[0]

    @staticmethod
    def _server_counters() -> Optional[tuple]:
        """(batches, rows, seconds with one under way, graphs replayed) of the process's network server, None when none serves
        (``nets.serve``)."""
        from ..nets import serve  # pylint: disable=import-outside-toplevel
        server = serve.running_server()
        return None if server is None else (server.batches, server.rows, server.busy,
                                            float(server.graphs and server.replaying))

    def take(self):
        self.wait()
        # Until the last family's pool finished (Perf56): until this call, as before, the rollout's time held the
        # wait for the learner too whenever the update ended after the rollout (the PPO arms: rollout_SPS then read
        # the update's pace and hid that the learner set it).
        self.rollout_seconds = (max(self._ended) if self._ended and None not in self._ended else time.time()) \
            - self._began
        now, began = self._server_counters(), self._served
        self.serve_stats = {}
        if now is not None and began is not None and self.rollout_seconds > 0:
            batches, rows, busy = (a - b for a, b in zip(now[:3], began[:3]))
            # The served network's side of the rollout: rows a batch, batches a second, the share of the rollout's
            # wall time a batch of the server's was under way (the rest no env waited for it), and whether it
            # replayed CUDA graphs (1) or ran the eager forward (0).
            self.serve_stats = {'charts/serve_rows_per_batch': rows / batches if batches else 0.0,
                                'charts/serve_batches_per_second': batches / self.rollout_seconds,
                                'charts/serve_busy': busy / self.rollout_seconds, 'charts/serve_graphs': began[3]}
            from ..nets import serve  # pylint: disable=import-outside-toplevel
            audit = serve.running_server().audit
            if audit is not None:       # ``$TRIFORCE_SERVE_AUDIT``: the run's graphed answers so far against eager
                self.serve_stats.update({f'charts/serve_audit_{key}': value for key, value in audit.items()})
        if self.rollout_seconds > 0 and len(self.collectors) > 1 and self._ended and None not in self._ended:
            # The families' barrier (Perf56): the share of the envs' rollout time their family's pool had finished
            # and waited for the slowest family's (each pool steps its envs a fixed number of decisions).
            end = max(self._ended)
            idle = sum(f.envs * (end - ended) for f, ended in zip(self.families, self._ended))
            self.serve_stats['charts/rollout_family_wait'] = idle / (self.num_envs * self.rollout_seconds)
        self.episodes = []
        for i, collector in enumerate(self.collectors):
            collector._result = {'seconds': self.rollout_seconds}  # pylint: disable=protected-access
            collector.take()
            self.episodes += [{**e, 'family': self.keys[i]} for e in collector.episodes]
            if self.sampler is not None:
                self.sampler.observe(self.keys[i], collector.episodes)

    def _ready_lean(self, network, device) -> Optional[list]:
        """``ready``'s work on one copy of the rollouts (``triforce.lean``); returns the teachers' labels."""
        buffers = [collector.buffer for collector in self.collectors]
        for buffer in buffers:
            buffer.upload(device, self.reads)
        if self.lean >= 2:
            stores = [part for buffer in buffers for part in (buffer.card['obs'], buffer.card['last'])]
            grids = [part.pop('grid') for part in stores]
            table, number = once_each(torch.cat(grids))
            # Every forward encodes the whole table: worth it while it stays far below a minibatch's rows.
            self.serve_stats['charts/different_grids'] = float(len(table))
            for part, own in zip(stores, number.split([len(g) for g in grids])):
                part.update({GRID_ROW: own, GRID_TABLE: table})
        last = [buffer.recompute(network, device, keep=self.keep_aux if self.lean >= 2 else ()) for buffer in buffers]
        for buffer in buffers:
            buffer.add_bootstrap()
        compute_returns_together(buffers, last)
        self.by_family = {key: collector.measure() for key, collector in zip(self.keys, self.collectors)}
        return None if self.teachers is None else self.teachers.label_weighted(self.keys, buffers)

    def ready(self, network, device) -> RolloutMetrics:
        began = time.time()
        labels = None
        if self.lean:
            labels = self._ready_lean(network, device)
        else:
            self.by_family = {key: collector.ready(network, device)
                              for key, collector in zip(self.keys, self.collectors)}
            if self.teachers is not None:
                labels = []
                for key, collector in zip(self.keys, self.collectors):
                    obs, masks = BufferSet.rows(collector.buffer)
                    labels.append(self.teachers.label(key, obs, masks))
        self.buffer = BufferSet(self.keys, [c.buffer for c in self.collectors], labels,
                                None if self.teachers is None else [self.teachers.weights[k] for k in self.keys])
        self.recompute_seconds = time.time() - began
        merged = RolloutMetrics()
        for collector in self.collectors:
            buffer = collector.buffer
            merged.add_steps(buffer.actions.reshape(-1, 3).numpy(), buffer.frames.reshape(-1).numpy(),
                             buffer.interrupts.reshape(-1).numpy())
            for event in collector.episodes:
                merged.add_episode(event['info'])
        merged.cohorts = [c for m in self.by_family.values() for c in m.cohorts]
        merged.extra = {}
        return merged

    def family_metrics(self) -> dict:
        """The last rollout's summary metrics per family, as ``family/<key>/<metric>``, with each family's share of
        the rows (``rows_share``), the hits Link took an episode (``hits_taken_per_episode``: the decisions that lost
        health over the episodes the rollout ended, the bench's hits a visit) and the Bubble touches
        (``bubble_touches_per_episode``: the decisions a Bubble's touch landed in, round 38), the aimless score's
        (round 38: ``waste_frames_per_episode``, the frames calm decisions added to their stretches' waste, and
        ``calm_share``, the share of decisions that were calm), the frames its decisions
        played (``frames_per_decision``) and, with ``tried``, the frames the look-ahead's trials emulated
        (``tried_frames_per_decision``), the largest absolute reward one of its steps was paid
        (``reward_abs_max``); with a sampler, its ``need`` and ``recent_success``."""
        result = {f'family/{key}/{name}': value for key, metrics in self.by_family.items()
                  for name, value in metrics.summary().items() if isinstance(value, (int, float))}
        if self.buffer is not None:
            for key, buffer in zip(self.keys, self.buffer.buffers):
                result[f'family/{key}/rows_share'] = buffer.rows / self.buffer.rows
                result[f'family/{key}/reward_abs_max'] = buffer.reward_abs_max
                ended = float(buffer.dones[:, 1:].sum())
                if ended:
                    result[f'family/{key}/hits_taken_per_episode'] = float((buffer.health_lost > 0).sum()) / ended
                    result[f'family/{key}/bubble_touches_per_episode'] = float(buffer.blocked.sum()) / ended
                    result[f'family/{key}/waste_frames_per_episode'] = float(buffer.waste.sum()) / ended
                result[f'family/{key}/calm_share'] = float(buffer.calm.float().mean())
                result[f'family/{key}/frames_per_decision'] = float(buffer.frames.float().mean())
                if buffer.tried_frames is not None:
                    result[f'family/{key}/tried_frames_per_decision'] = float(buffer.tried_frames.float().mean())
        if self.sampler is not None:
            for key in self.keys:
                result[f'family/{key}/need'] = self.sampler.need(key)
                recent = self.sampler.success(key)
                if recent is not None:
                    result[f'family/{key}/recent_success'] = recent
        return result

    def close(self):
        for pool in self.pools:
            pool.close()


class NeedSampler:
    """Rows per family by need (docs/lab.md "Sampling across families"): a family's need is how far its success over
    its last ``window`` episodes of the run is below its target (``targets``; a family with no episode yet needs
    its whole target); its share of the rows is ``(floor + need) / Σ (floor + need)``.  With every family at its
    target the shares are equal; ``floor`` keeps every family in the rollout."""

    def __init__(self, targets: dict[str, float], floor: float = 0.05, window: int = 100):
        if floor <= 0:
            raise ValueError("the need floor must be above 0 (every family keeps some rows)")
        self.targets = dict(targets)
        self.floor = floor
        self.recent = {key: deque(maxlen=window) for key in targets}

    @staticmethod
    def teacher_targets(keys, reference: Path) -> dict[str, float]:
        """Each key's success on the yardstick in ``reference`` (``lab/reference.json``: today's networks), the
        student's target: "below its teacher"."""
        data = json.loads(Path(reference).read_text(encoding='utf-8'))['keys']
        missing = [k for k in keys if k not in data]
        if missing:
            raise SystemExit(f"{reference} has no {missing}")
        return {k: float(data[k]['success']) for k in keys}

    def observe(self, key: str, episodes: list):
        """Adds a rollout's finished episodes of ``key`` (``episode`` events)."""
        for event in episodes:
            self.recent[key].append(event['info'].get('outcome') == 'success')

    def state(self) -> dict:
        """What a resumed run restores (``restore``): each family's recent outcomes, oldest first."""
        return {key: [bool(x) for x in recent] for key, recent in self.recent.items()}

    def restore(self, state: dict):
        """The recent outcomes ``state`` saved; a family it does not name starts empty."""
        for key, recent in self.recent.items():
            recent.clear()
            recent.extend(bool(x) for x in state.get(key, ()))

    def success(self, key: str) -> Optional[float]:
        recent = self.recent[key]
        return sum(recent) / len(recent) if recent else None

    def need(self, key: str) -> float:
        success = self.success(key)
        return self.targets[key] if success is None else max(0.0, self.targets[key] - success)

    def shares(self) -> dict[str, float]:
        weights = {key: self.floor + self.need(key) for key in self.targets}
        total = sum(weights.values())
        return {key: w / total for key, w in weights.items()}

    def steps(self, envs: dict[str, int], rows: int, unit: int = 1) -> dict[str, int]:
        """Decisions an env per family (``envs``: envs per family) so each takes about its share of ``rows``, in
        multiples of ``unit`` (at least one)."""
        shares = self.shares()
        return {key: max(unit, round(shares[key] * rows / envs[key] / unit) * unit) for key in envs}

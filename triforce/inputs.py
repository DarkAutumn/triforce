"""The declared inputs of a task and the checks that each is there (round 40, the owner: a run's input that resolves
to nothing is an error that names where it looked, never "none"; where none is a legitimate recipe, the task file
declares it, so absence and "none" can be told apart).

A task (``specialists/<name>.yaml`` or an experiment's yaml) declares:

- ``start_states``: globs of seed states; **every glob must match at least one file** (``check_start_states``: a
  glob that matched nothing was dropped and the family trained on the others).
- ``harvested_fraction`` > 0: harvested start states the resets draw; **the family's harvested dir must hold some
  of its namespaces** (``check_harvested``; the native pool refuses too, at build and when a file goes missing under
  a running pool), **and be a harvest it may draw** (2.0.3.0, ``triforce.arrivals``: of the model ``harvested_from``
  names, else ``arrivals_from``, of its route, validated against today's route, walk and state format; M2, M3). A
  task naming a store snapshot (``harvested_snapshot``) needs the store to hold it, whatever its share
  (``named_snapshot_missing``, which the preflight reports use too).
- ``ram_randomization.chain_hp`` / ``chain_bombs`` > 0 with ``arrivals_from`` naming a model (2.0.3.0): the seed
  resets draw hearts and bombs from the fitted table; **the namespace's table must be fitted from that model on
  today's route's steps** (``check_arrival_table``: before the refit such a task drew nothing from it without a word),
  **and every seed door with fewer than ``MIN_CHAIN_SAMPLES`` arrivals there is declared**, by the table
  (``provenance.mapping.unfitted``: after a route change) or by the task (``ram_randomization.fallback_doors``).
- ``curriculum.enabled``: a track for **every seed state, except those ``curriculum.untracked`` declares** (globs of
  state names; ``check_curriculum``: a seed state without a track trained without one, seen only in ``run.json``).
  A training draws only those tracks (``seed_tracks``; 2.0.3.0, the owner, Dec 4: "tracks that are no seed of the
  task are filtered out", the native ``Curriculum::of_seeds``): another route's track in the family's folder, a
  retired door's (its state is no seed any more) and a declared seed's are left out, so a track from a door that
  waits for its route's next walk is a seed's, refused with it (``check_pending_walk``). Reported, not refused
  (2.0.3.0, an owner question): track points inside the room whose file carries no watch (``watch_note``:
  ``TFZSTATE`` 6, every track explored before 2.0.3.0), whose starts begin unwatched. A *phase track* (2.0.4.0, T4: a
  ``trajectory.json`` with a ``phase``, ``scripts/phase_starts.py``) is no track here (``track_starts`` leaves it
  out); with ``curriculum.phase_starts`` above 0 **some seed state must have one** (``seed_phase_tracks``, untracked
  seeds too, as the native curriculum keeps them), and a task that ends a missed whirlwind as a failure
  (``endings: whirlwind-missed``, 2.0.5.1) must have its ``dock`` starts **at every whirlwind door** (``dock_gaps``:
  the draw is a door alike, so tracks at one dock alone would send the whole share there).
- ``demos: {files, coeff[, groups]}``: demonstration files the trainings clone; **every file must be in the demos data
  folder**
  (``task_demos``: ``paths.data_dir('demos')``, the checkout's ``target/demos`` while it has one, else the store's
  current snapshot).

The entry points call these before they wait for their turn (``triforce train``, ``triforce evaluate``, the lab's
trainer; ``task_demos`` the two trainers); a failure raises ``MissingInput`` and the tool exits 2 with its message.
Locations come from the config and ``triforce.paths`` only."""

import fnmatch
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from . import _native, paths


class MissingInput(Exception):
    """A declared input resolves to nothing (the message names where it looked)."""


def _stem(path: str) -> str:
    name = Path(path).name
    return name[:-len('.state')] if name.endswith('.state') else name


def _where(kind: str, folder) -> str:
    """``folder``'s missing-data note: when its parent (the kind's folder) is not there, the rule's two places
    (``paths.data_missing``: the caller's folder, the store's current snapshot)."""
    parent = Path(folder).parent
    return '' if parent.exists() else f"; {paths.data_missing(kind, parent)}"


def check_start_states(config, states_dir=None) -> dict:
    """Each ``start_states`` glob's matches (glob -> state names); raises ``MissingInput`` naming the globs that match
    no file under the states dir."""
    matched = {pattern: [_stem(p) for p in config.replace(start_states=[pattern]).resolve_start_states(states_dir)]
               for pattern in config.start_states}
    empty = [pattern for pattern, names in matched.items() if not names]
    if empty:
        where = states_dir or _native.paths()['states_dir']
        raise MissingInput(f"{config.name}: start_states {empty} match no state file under {where} ({_routes(config)});"
                           f" remove the glob from the task or build its states")
    return matched


def _routes(config) -> str:
    routes = config.to_dict().get('state_routes')
    return (f"the states of routes {routes}" if routes
            else "the states every task draws: the bare names and the `default_states` routes'")


def named_snapshot_missing(task: str, snapshot: Optional[str]) -> Optional[str]:
    """Why the harvested snapshot task ``task`` names (its ``harvested_snapshot``) cannot be read: the store does not
    hold it (None: it names none, or the store holds it). One message for the training's checks and the preflight
    reports."""
    if snapshot is None:
        return None
    try:
        paths.data('harvested', snapshot)
    except paths.MissingError as error:
        return f"{task} names harvested_snapshot {snapshot!r}: {error}"
    return None


def check_harvested(config, states_dir=None) -> list[str]:
    """The harvested start states the family draws (``harvested_fraction`` > 0; none drawn: []); raises
    ``MissingInput`` when it draws them and its harvested dir holds none of its namespaces, or (2.0.3.0) when the
    harvest is not one it may draw (``arrivals.harvest_problems`` of the folder the family's states are in: the
    harvest of another model than the task's ``harvested_from``, else its ``arrivals_from``, of another route, or last
    validated against another route, walk or state format than this checkout's; a task that names a model also needs
    the harvest to say what it is of, its ``harvest.json``). A task naming a store snapshot (``harvested_snapshot``)
    that the store does not hold is refused whatever its share (``named_snapshot_missing``)."""
    if (missing := named_snapshot_missing(config.name, config.harvested_snapshot)) is not None:
        raise MissingInput(missing)
    if config.harvested_fraction <= 0:
        return []
    found = config.resolve_harvested_states(states_dir)
    folder = config.harvested_dir(states_dir)
    if not found:
        raise MissingInput(f"{config.name} draws {config.harvested_fraction:.0%} of its resets from harvested start "
                           f"states and {folder} holds none ({_routes(config)}){_where('harvested', folder)}")
    from .arrivals import harvest_model, harvest_problems  # pylint: disable=import-outside-toplevel
    problems = harvest_problems(Path(folder).parent, harvest_model(config.to_dict()),
                                config.to_dict().get('state_routes'))
    if problems:
        raise MissingInput(f"{config.name} draws {config.harvested_fraction:.0%} of its resets from harvested start "
                           f"states it may not draw: {'; '.join(problems)}")
    return found


def check_route_tables(config, states_dir=None, start_state: Optional[str] = None) -> None:
    """No arrival table, no training (the lead, Dec 25): a task of a route's own namespace (it names the route in
    ``state_routes``, or draws seed states of the namespace, or the run is pinned to one: ``start_state``) trains only
    once that namespace has a fitted arrival table (``triforce/chain_hp.<ns>.json``), whatever shares the task draws
    from it and whether or not the route's states are installed yet. Every launcher asks it: ``triforce.train``
    (``check_task``, and by itself for a pinned start) and the lab (``lab.collect.parse_families``). It keeps a training
    on a route nobody has played from starting on the ``hp`` draw, fallback hearts, by accident; and, with the reset
    rule (``triforce/entry_rule.<ns>.json``) asked for too, from drawing monster layouts no game shows at its doors
    (the 100% route's was missing on Dec 26, and only ``start_audit`` said so). Raises ``MissingInput`` naming the
    file; ``check_arrival_table`` judges what the arrival table holds."""
    from .chain_hp import table_path                   # pylint: disable=import-outside-toplevel
    named = {_native.route_namespace(route) for route in config.to_dict().get('state_routes') or []}
    starts = config.resolve_start_states(states_dir) if start_state is None else [start_state]
    drawn = {_native.state_namespace(_stem(p)) for p in starts}
    for namespace in sorted(ns for ns in named | drawn if ns):
        path = Path(table_path(namespace))
        if not path.is_file():
            raise MissingInput(
                f"{config.name} draws start states of the namespace {namespace!r} and {path} is not there: no arrival "
                f"table, no training (its resets would draw fallback hearts). Fit it from whole games of the route, a "
                f"queue job, with `python -m triforce.chain_hp --model NAME ...` and commit {path.name}")
        rule = path.with_name(f'entry_rule.{namespace}.json')
        if not rule.is_file():
            raise MissingInput(
                f"{config.name} draws start states of the namespace {namespace!r} and {rule} is not there: no reset "
                "rule, no training (its resets would draw monster layouts no game shows at those doors). Build it with "
                f"`scripts/experiments/r43_seeds.py` (`reach`, then `rule` or `harvested`) and commit {rule.name}")


def check_arrival_table(config, states_dir=None) -> dict[str, str]:
    """The fitted table a task draws its seed resets' hearts and bombs from (2.0.3.0: ``ram_randomization.chain_hp``
    or ``chain_bombs`` above 0 with ``arrivals_from`` naming the model; the review of ``starts65``: before the refit
    such a task silently drew nothing from it, the Nov 23 failure, "a run drew nothing from an input that was not
    there"). Returns the seed doors that keep the ``hp`` and ``bombs`` draws, door -> why: the table holds fewer than
    ``MIN_CHAIN_SAMPLES`` arrivals there and says why (``provenance.mapping.unfitted``: after the route change) or the
    task declares it (``ram_randomization.fallback_doors``, globs of doors with the reason); {} for a task that draws
    nothing from a named model's table. Raises ``MissingInput`` when a namespace the task draws seed states from has
    no table fitted from that model on today's route's steps (none, the old format, another model, another route's
    steps), naming the refit and the overlay that trains on the old draws instead; or when a seed door falls back
    and nothing declares it. The native loader (``env::config::GameData::check_chain_hp``) checks the table's model
    for every load and refuses nothing before the refit: every specialist loads, a training does not start."""
    from .arrivals import door_name, route_identity   # pylint: disable=import-outside-toplevel
    from .chain_hp import table_path                   # pylint: disable=import-outside-toplevel
    spec, named = config.to_dict()['ram_randomization'], config.arrivals_from
    shares = {key: spec.get(key) or 0.0 for key in ('chain_hp', 'chain_bombs')}
    if named is None or not any(share > 0 for share in shares.values()):
        return {}
    drawn = ' and '.join(f"{key} {share:g}" for key, share in shares.items() if share > 0)
    declared = spec.get('fallback_doors') or {}
    by_namespace = defaultdict(list)
    # A seed that is no door's (the game start, `start`) is no arrival and draws nothing from any table.
    for seed in sorted(_stem(p) for p in config.resolve_start_states(states_dir)):
        if _native.state_name(seed) is not None:
            by_namespace[_native.state_namespace(seed)].append(seed)
    fallback = {}
    for ns, seeds in sorted(by_namespace.items(), key=str):
        path = Path(table_path(ns))
        table = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
        provenance = (table or {}).get('provenance') or {}
        if table is None:
            problem = f"{path} is not there"
        elif 'doors' not in table:
            problem = f"{path} is of the old format (hearts by room, fitted from no named model's play)"
        elif provenance.get('model') != named:
            problem = f"{path} was fitted from {provenance.get('model')!r}"
        elif (provenance.get('identity') or {}).get('route_steps_sha256') != route_identity(provenance.get('route')):
            problem = (f"{path} was fitted on route {provenance.get('route')}'s steps as they were, not today's (a "
                       f"route change moves its doors)")
        else:
            problem = None
        if problem:
            raise MissingInput(
                f"{config.name} draws {drawn} of its seed resets' hearts and bombs from the table fitted from "
                f"{named}'s arrivals (arrivals_from), and {problem}: refit it, a queue job, with `python -m "
                f"triforce.chain_hp --model {named}` and commit {path.name}; or train on the hp and bombs draws alone "
                f"with an overlay of the task: `ram_randomization: {{chain_hp: 0, chain_bombs: 0, reasons: "
                f"{{chain_hp: WHY, chain_bombs: WHY}}}}`")
        unfitted = (provenance.get('mapping') or {}).get('unfitted') or {}
        missing = []
        for seed in seeds:
            door = door_name(*_native.state_name(seed))
            if len((table['doors'].get(door) or {}).get('hearts') or []) >= _native.MIN_CHAIN_SAMPLES:
                continue
            why = unfitted.get(door) or next((reason for glob, reason in declared.items()
                                              if fnmatch.fnmatchcase(door, glob)), None)
            if why is None:
                missing.append(door)
            else:
                fallback[door] = why
        if missing:
            missing = sorted(set(missing))
            raise MissingInput(
                f"{config.name}: {path} holds fewer than {_native.MIN_CHAIN_SAMPLES} arrivals at {len(missing)} of its "
                f"seed doors, which then keep the hp and bombs draws, and neither the table nor the task says why: "
                f"{missing}. Declare them in the task's ram_randomization.fallback_doors (a door glob: the reason)")
        # The native loader refuses a table with no fitted door in any of the task's rooms at the first env
        # (`GameData::check_chain_hp`, "one of its rooms"): refused here before the job waits (FableData82 P3).
        rooms = {tuple(int(part, 0) for part in room.strip('()').split(',')[:2]) for room in config.to_dict()['rooms']}
        if not any(len(door.get('hearts') or []) >= _native.MIN_CHAIN_SAMPLES
                   and (m := re.match(r'(\d+)_([0-9a-f]{2})', name)) and (int(m[1]), int(m[2], 16)) in rooms
                   for name, door in table['doors'].items()):
            raise MissingInput(
                f"{config.name}: {path} holds no door with {_native.MIN_CHAIN_SAMPLES} arrivals or more in any of the "
                f"task's rooms, which the env refuses at its first reset (every seed door unfitted: "
                f"{sorted(fallback)}); train on the hp and bombs draws alone with an overlay of the task: "
                f"`ram_randomization: {{chain_hp: 0, chain_bombs: 0, reasons: {{chain_hp: WHY, chain_bombs: WHY}}}}`")
    return fallback


def _entry_stem(ns, name) -> str:
    stem = 'unnamed' if name is None else (f"{name[0]}_{name[1]:02x}{'cave' if name[2] else name[3][0].lower()}"
                                           + (f'_v{name[4]}' if name[4] > 1 else ''))
    return (f'{ns}_' if ns else '') + stem


def small_harvested_entries(found: list[str]) -> dict[str, int]:
    """The harvested room entries of ``found`` the pool leaves out (``env::start_states::MIN_HARVESTED_ENTRY``, round
    42: every entry gets an equal share of the harvested resets, so a handful of recovery states would take as much as
    a thousand): entry stem -> its count, while some entry has at least that many."""
    counts = Counter((_native.state_namespace(path), _native.state_name(path)) for path in found)
    if not any(n >= _native.MIN_HARVESTED_ENTRY for n in counts.values()):
        return {}
    return {_entry_stem(ns, name): n for (ns, name), n in sorted(counts.items(), key=str)
            if n < _native.MIN_HARVESTED_ENTRY}


def harvested_gaps(config, found: list[str], states_dir=None) -> dict[str, int]:
    """The seed doors of a task drawing harvested states (``harvested_fraction`` > 0) that the pool gives no
    harvested start (2.0.4.0, the lead: "missing is an error", said where it happens): door stem -> its harvested
    count, for a door with no harvested state of its own, or fewer than ``MIN_HARVESTED_ENTRY`` while the pool drops
    such entries (``small_harvested_entries``). Every reset of such a door starts from its seed state; {} when every
    door draws its arrivals, or the task draws none."""
    if config.harvested_fraction <= 0:
        return {}
    counts = Counter((_native.state_namespace(path), _native.state_name(path)) for path in found)
    dropped = any(n >= _native.MIN_HARVESTED_ENTRY for n in counts.values())
    seeds = sorted({(_native.state_namespace(p), _native.state_name(p))
                    for p in config.resolve_start_states(states_dir)}, key=str)
    return {_entry_stem(ns, name): counts[(ns, name)] for ns, name in seeds
            if counts[(ns, name)] == 0 or (dropped and counts[(ns, name)] < _native.MIN_HARVESTED_ENTRY)}


def untracked(config) -> list[str]:
    """``curriculum.untracked``: the globs of the seed states the task declares to train without a track."""
    return list(config.to_dict()['curriculum'].get('untracked') or [])


def _successful_tracks(trajectories):
    """(track name, its trajectory.json) of every track as the native curriculum loads them (``load_tracks``): only a
    track whose ``success`` is true and that holds at least one point (``[0-9]*.state``)."""
    for meta in sorted(Path(trajectories).glob('*/trajectory.json')):
        data = json.loads(meta.read_text(encoding='utf-8'))
        if data.get('success') is True and any(meta.parent.glob('[0-9]*.state')):
            yield meta.parent.name, data


def _start(name: str, data: dict) -> str:
    start = data.get('start_state')
    return _stem(str(start)) if start else name


def track_starts(trajectories) -> dict[str, str]:
    """Track name -> the seed state it was explored from (``<trajectories>/<track>/trajectory.json``
    ``start_state``), as the native curriculum loads them (``load_tracks``): only a track whose ``success`` is true
    and that holds at least one point (``[0-9]*.state``); no phase track (``phase_tracks``)."""
    return {name: _start(name, data) for name, data in _successful_tracks(trajectories) if data.get('phase') is None}


# The phase kinds a phase track may name (`env::curriculum::PHASE_KINDS`: any other fails every load of the folder).
PHASE_KINDS = ('clear', 'flush', 'dock', 'open-wall', 'wrap', 'push', 'clock')


def phase_tracks(trajectories, kinds=()) -> dict[str, str]:
    """Phase track name -> its seed state (2.0.4.0, T4: a ``trajectory.json`` with a ``phase``; its ``0000.state`` a
    moment inside the room, drawn at ``curriculum.phase_starts``), of ``kinds`` only when it names any; a kind not in
    ``PHASE_KINDS`` is refused (``MissingInput``), as the native loader refuses it."""
    found = {}
    for name, data in _successful_tracks(trajectories):
        if data.get('phase') is None:
            continue
        if data['phase'] not in PHASE_KINDS:
            raise MissingInput(f"{trajectories}/{name}: phase {data['phase']!r} is no phase kind {PHASE_KINDS}")
        if not kinds or data['phase'] in kinds:
            found[name] = _start(name, data)
    return found


def phase_share(config) -> float:
    """``curriculum.phase_starts``: the share of resets drawn from phase tracks (0: off)."""
    return float(config.to_dict()['curriculum'].get('phase_starts') or 0.0)


def seed_phase_tracks(config, trajectories, states_dir=None) -> dict[str, str]:
    """The phase tracks a training of ``config`` draws (name -> seed state): none while ``curriculum.phase_starts`` is
    0, else those of its seed states and of its ``curriculum.phase_kinds`` (none named: every kind), whatever
    ``curriculum.untracked`` says (``Curriculum::of_seeds``)."""
    if phase_share(config) <= 0:
        return {}
    seeds = {_stem(p) for p in config.resolve_start_states(states_dir)}
    kinds = config.to_dict()['curriculum'].get('phase_kinds') or ()
    return {track: start for track, start in phase_tracks(trajectories, kinds).items() if start in seeds}


# The ending a task names to end a missed whirlwind as a failure (`env::end_conditions::WHIRLWIND_MISSED`), and the
# fewest `dock` phase tracks (`scripts/dock_starts.py`) each of its whirlwind doors then needs where it draws phase
# starts: one round of the builder's waits (every multiple of 4 frames of a span a little over the Zora's cycle).
WHIRLWIND_MISSED = 'whirlwind-missed'
MIN_DOCK_STARTS = 49


def dock_gaps(config, trajectories, states_dir=None) -> dict[str, int]:
    """The whirlwind doors of a task that teaches the dock warps' moment (it names ``whirlwind-missed`` and draws
    phase starts) with fewer than ``MIN_DOCK_STARTS`` ``dock`` phase tracks in ``trajectories``: door -> how many it
    has. A whirlwind door is a seed state whose route step leaves by ``recorder``. Empty for any other task."""
    fields = config.to_dict()
    if phase_share(config) <= 0 or WHIRLWIND_MISSED not in (fields.get('endings') or {}):
        return {}
    recorder = {(_native.route_namespace(route), step['level'], step['room'], step['in_cave'], step['entry'],
                 step['visit'])
                for route in fields.get('state_routes') or [] for step in _native.route_steps(route)
                if step['exit'] == 'recorder'}
    have = Counter(_start(name, data) for name, data in _successful_tracks(trajectories) if data.get('phase') == 'dock')
    gaps = {}
    for path in config.resolve_start_states(states_dir):
        named = _native.state_name(path)
        if named is not None and (_native.state_namespace(path), *named) in recorder \
                and have[_stem(path)] < MIN_DOCK_STARTS:
            gaps[_stem(path)] = have[_stem(path)]
    return gaps


def declaration(missing, seeds) -> list[str]:
    """``curriculum.untracked`` globs covering exactly ``missing`` among ``seeds`` (a room entry's chains ``x_0``,
    ``x_1``, ``x_2`` as one ``x_[0-9]`` when none of them has a track), for the refusal's message."""
    out = set()
    for name in missing:
        glob = re.sub(r'_\d+$', '_[0-9]', name)
        out.add(glob if set(fnmatch.filter(seeds, glob)) <= set(missing) else name)
    return sorted(out)


def seed_tracks(config, trajectories, states_dir=None) -> dict[str, str]:
    """The tracks of ``trajectories`` a training of ``config`` draws (``track_starts``, name -> seed state): those
    explored from one of its seed states that ``curriculum.untracked`` does not declare, as the native
    ``Curriculum::of_seeds`` keeps them (2.0.3.0, the owner, Dec 4: "tracks that are no seed of the task are filtered
    out")."""
    seeds = {_stem(p) for p in config.resolve_start_states(states_dir)}
    declared = untracked(config)
    return {track: start for track, start in track_starts(trajectories).items()
            if start in seeds and not any(fnmatch.fnmatchcase(start, g) for g in declared)}


def check_curriculum(config, trajectories, states_dir=None) -> dict:
    """The curriculum's tracks a training draws (``seed_tracks``: name -> seed state, and ``seed_phase_tracks``);
    raises ``MissingInput`` when a seed state of the task has no track and ``curriculum.untracked`` does not declare
    it, when ``curriculum.phase_starts`` is on and no seed state has a phase track, or when a whirlwind door of a task
    that teaches the dock warps' moment lacks its ``dock`` starts (``dock_gaps``). A task that declares every seed
    untracked and draws no phase start draws none (empty), as the lab trains it with the curriculum off
    (``lab.collect``)."""
    starts = seed_tracks(config, trajectories, states_dir)
    seeds = sorted(_stem(p) for p in config.resolve_start_states(states_dir))
    declared = untracked(config)
    have = set(starts.values())
    missing = [s for s in seeds if s not in have and not any(fnmatch.fnmatchcase(s, g) for g in declared)]
    if not starts and (missing or not seeds):
        raise MissingInput(f"{config.name}: the curriculum is on and {trajectories} holds no track "
                           f"(<track>/trajectory.json) of its seed states{_where('trajectories', trajectories)}")
    if missing:
        raise MissingInput(f"{config.name}: {len(missing)} of {len(seeds)} seed states have no curriculum track in "
                           f"{trajectories} and the task does not declare them: {missing}. Explore them, or add to "
                           f"the task's curriculum.untracked: {declaration(missing, seeds)}")
    phases = seed_phase_tracks(config, trajectories, states_dir)
    if phase_share(config) > 0 and not phases:
        raise MissingInput(f"{config.name}: curriculum.phase_starts is {phase_share(config)} and {trajectories} holds "
                           f"no phase track (trajectory.json `phase`, scripts/phase_starts.py) of its seed states"
                           f"{_where('trajectories', trajectories)}")
    lacking = dock_gaps(config, trajectories, states_dir)
    if lacking:
        raise MissingInput(f"{config.name}: it ends a missed whirlwind as a failure and draws phase starts, and "
                           f"{trajectories} holds fewer than {MIN_DOCK_STARTS} `dock` phase tracks "
                           f"(scripts/dock_starts.py) at {lacking} (door: its tracks): the share would go to the "
                           f"other doors alone")
    return {**starts, **phases}


# The override of `check_pending_walk` (any value but empty or 0): the suites play the pending doors' rooms as they
# are saved; a training or an evaluation that sets it says so in its command.
ALLOW_PENDING_WALK = 'TRIFORCE_ALLOW_PENDING_WALK'


def _allow_pending() -> bool:
    return os.environ.get(ALLOW_PENDING_WALK, '0') not in ('', '0')


def pending_states(names, states_dir=None) -> dict:
    """The state names among ``names`` that wait for their route's next walk (``entry_states.pending_walk``), name ->
    ``rebuild`` or ``retired``; a bare name or a route without a walk record is never pending."""
    from . import entry_states                                   # pylint: disable=import-outside-toplevel
    states_dir = str(states_dir or _native.paths()['states_dir'])
    by_namespace: dict = {}
    pending = {}
    for name in names:
        namespace = entry_states.state_namespace(name)
        if namespace is None:
            continue
        if namespace not in by_namespace:
            try:
                route = entry_states.namespace_route(namespace)
            except ValueError:
                route = None
            by_namespace[namespace] = entry_states.pending_walk(route, states_dir) if route else {}
        kind = by_namespace[namespace].get(f'{name}.state')
        if kind is not None:
            pending[name] = kind
    return pending


def check_pending_walk(config, states_dir=None) -> dict:
    """The seed states of ``config`` that wait for their route's next walk (``entry_states.pending_walk``: the route
    changed after its walk; 2.0.3.0, ``d3first`` without the red ring's stretch and 0x47's heart), name -> ``rebuild``
    or ``retired``; raises ``MissingInput`` naming them unless ``$TRIFORCE_ALLOW_PENDING_WALK`` is set: such a state
    holds what the old route brought to its door (a heart container more, the old walk's bombs and kills), or a door
    the route no longer has."""
    pending = pending_states((_stem(p) for p in config.resolve_start_states(states_dir)), states_dir)
    if pending and not _allow_pending():
        raise MissingInput(
            f"{config.name}: {len(pending)} of its start states wait for their route's next walk (the route changed "
            f"after the walk that made them): {', '.join(f'{name} ({kind})' for name, kind in sorted(pending.items()))}; "
            f"walk the route first (`python -m triforce.entry_states walk`, then `install`), or set "
            f"${ALLOW_PENDING_WALK}=1 to start from them as they are")
    return pending


# The override of `check_pending_refit` (any value but empty or 0), as `ALLOW_PENDING_WALK`: a training that sets it
# says so in its command.
ALLOW_PENDING_REFIT = 'TRIFORCE_ALLOW_PENDING_REFIT'
# The override of `check_unfitted_hearts` (any value but empty or 0): the owner's ruling for stage 1 of 2.0.3.0
# (decisions, Dec 5: "Heart values from Dungeon 8's exit on: off for stage 1", refitted before the PPO stage); a
# training that sets it says so in its command.
ALLOW_UNFITTED_HEARTS = 'TRIFORCE_ALLOW_UNFITTED_HEARTS'


def late_heart_rows(config, marker: str, states_dir=None) -> tuple[Optional[str], dict]:
    """The seed states of ``config`` (and so its curriculum tracks' seeds: ``seed_tracks``) whose route step is at or
    after their heart-value table's ``marker`` (``pending_refit`` or ``unfitted``: ``{from_step, why}``,
    ``triforce/heart_value[.<ns>].json``), as (the marker's ``why``, state name -> step); none when the task prices no
    hearts from the table (``reward.heart_value``: ``exit`` or ``potential``)."""
    from . import entry_states                                   # pylint: disable=import-outside-toplevel
    from .heart_value import table_path                          # pylint: disable=import-outside-toplevel
    heart_value = config.to_dict()['reward']['heart_value']
    if not (heart_value.get('exit') or heart_value.get('potential')):
        return None, {}
    states_dir = Path(states_dir or _native.paths()['states_dir'])
    names = {_stem(p) for p in config.resolve_start_states(str(states_dir))}
    tables: dict = {}
    late, why = {}, None
    for name in sorted(names):
        namespace = entry_states.state_namespace(name)
        if namespace not in tables:
            path = Path(table_path(namespace))
            mark = json.loads(path.read_text(encoding='utf-8')).get(marker) if path.is_file() else None
            tables[namespace] = (mark, entry_states.RouteIndex(entry_states.namespace_route(namespace))
                                 if mark else None)
        mark, index = tables[namespace]
        step = index.step_of(str(states_dir / f'{name}.state')) if mark else None
        if step is not None and step >= mark['from_step']:
            late[name] = step
            why = mark.get('why')
    return why, late


def check_pending_refit(config, states_dir=None) -> dict:
    """The seed states of ``config`` at or after their heart-value table's ``pending_refit.from_step``
    (``late_heart_rows``: a table ``python -m triforce.heart_value --realign`` carried onto a changed route; from
    there each row is the old route's), state name -> step; raises ``MissingInput`` naming them unless
    ``$TRIFORCE_ALLOW_PENDING_REFIT`` is set.  2.0.3.0 (the review of route65): the realigned ``d3first`` table passes
    the native ``HeartValues::check``, so without this a Level 9 family would price hearts from the ring-era rows once
    the walk is installed."""
    _, late = late_heart_rows(config, 'pending_refit', states_dir)
    if late and os.environ.get(ALLOW_PENDING_REFIT, '0') in ('', '0'):
        raise MissingInput(
            f"{config.name}: reward.heart_value prices hearts from a table that waits for its refit (`pending_refit`: "
            f"every row from its step on is the old route's), and {len(late)} of its starts are there: "
            f"{', '.join(f'{name} (step {step})' for name, step in late.items())}; refit the table from the route's "
            f"chains (`python -m triforce.heart_value <chain jsonl>... --route <route>`), or set "
            f"${ALLOW_PENDING_REFIT}=1 to price them from the old rows")
    return late


def check_unfitted_hearts(config, states_dir=None, log=None) -> dict:
    """The seed states of ``config`` at or after their heart-value table's ``unfitted.from_step``
    (``late_heart_rows``: rows left without curves, ``python -m triforce.heart_value --unfit-from``), state name ->
    step. There a task that prices hearts gets no in-room term and an exit part of hearts over containers: several
    times less per heart lost than in its fitted rooms (FableData82 P2). Raises ``MissingInput`` naming them and the
    table's why, unless ``$TRIFORCE_ALLOW_UNFITTED_HEARTS`` is set; then ``log`` (a print) states them."""
    why, late = late_heart_rows(config, 'unfitted', states_dir)
    if not late:
        return late
    starts = ', '.join(f'{name} (step {step})' for name, step in late.items())
    if os.environ.get(ALLOW_UNFITTED_HEARTS, '0') in ('', '0'):
        raise MissingInput(
            f"{config.name}: reward.heart_value prices hearts from a table whose rows from step "
            f"{min(late.values())} on are unfitted (`unfitted`: {why}), and {len(late)} of its starts are there: "
            f"{starts}; refit the table (`python -m triforce.heart_value <chain jsonl>... --route <route>`), or set "
            f"${ALLOW_UNFITTED_HEARTS}=1 to train them with hearts unpriced in the room")
    if log is not None:
        log(f"{config.name}: {len(late)} seed states price hearts from unfitted rows (no in-room term; "
            f"${ALLOW_UNFITTED_HEARTS} set; the table: {why}): {starts}")
    return late


def check_task(config, states_dir=None, trajectories: Optional[str] = None, log=None) -> dict[str, str]:
    """Every input a training of ``config`` declares (``trajectories``: its curriculum's folder, None without one).
    Returns the seed doors that keep the hp and bombs draws, with why (``check_arrival_table``); ``log`` states the
    seed states that train on unfitted heart rows (``check_unfitted_hearts``)."""
    check_route_tables(config, states_dir)      # first: a route without its table is refused for that, states or no
    check_start_states(config, states_dir)
    check_pending_walk(config, states_dir)
    check_harvested(config, states_dir)
    fallback = check_arrival_table(config, states_dir)
    if trajectories is not None:
        check_curriculum(config, trajectories, states_dir)
    check_pending_refit(config, states_dir)
    check_unfitted_hearts(config, states_dir, log)
    return fallback


def unwatched_track_points(trajectories) -> dict[str, list[str]]:
    """The curriculum's track points inside the room (``NNNN.state`` past ``0000``, the room's entry: a reset from
    one keeps the saved watch, ``zelda::Session::load_watched``) whose file carries no watch, by track (track ->
    point names; tracks with none left out). Every track explored before ``TFZSTATE`` 7 is such: its starts begin
    unwatched (a first look), not as the play that saved them had watched. A file whose watch is of a version this
    build does not read is refused at load and is not counted here. A phase track's ``0000`` is inside the room too
    (2.0.4.0, T4)."""
    out = {}
    phases = phase_tracks(trajectories)
    for track in sorted({**track_starts(trajectories), **phases}):
        points = sorted(Path(trajectories, track).glob('[0-9][0-9][0-9][0-9].state'))
        inside = [p for p in points if p.stem != '0000' or track in phases]
        bare = [p.stem for p in inside if _native.state_info(p.read_bytes())['watch'] is None]
        if bare:
            out[track] = bare
    return out


def watch_note(config, trajectories: Optional[str]) -> Optional[str]:
    """The preflight's report on the starts inside a room that carry no watch (``unwatched_track_points``), or None.
    A report, not a refusal: refusing them would refuse every curriculum training until the tracks are explored
    again (an owner question, 2.0.3.0); door states load without a watch anyway (the load drops it)."""
    if trajectories is None or not Path(trajectories).is_dir():
        return None
    bare = unwatched_track_points(trajectories)
    if not bare:
        return None
    count = sum(len(points) for points in bare.values())
    tracks = ', '.join(f'{track} ({len(points)})' for track, points in bare.items())
    return (f"{config.name}: {count} curriculum track points inside the room carry no watch (TFZSTATE 6, or none "
            f"saved) in {trajectories}: their starts begin unwatched, not as the play that saved them had watched; "
            f"tracks: {tracks}")


def task_demos(config, folder=None) -> tuple[list[Path], Optional[float], Optional[list[str]]]:
    """The task's ``demos:`` as (files, coeff, groups) (none declared: ([], None, None); ``groups``: one group name a
    file, None when the task names none): each name under ``folder`` (a named demos snapshot: ``lab --data demos=``),
    else the demos data folder (``paths.data_dir('demos')``); raises ``MissingInput`` naming where the rule looks (the
    checkout's folder, the store's current snapshot) when a file is not there."""
    demos = config.to_dict().get('demos')
    if not demos:
        return [], None, None
    folder = Path(folder) if folder is not None else paths.data_dir('demos')
    files = [folder / name for name in demos['files']]
    missing = [name for name, path in zip(demos['files'], files) if not path.is_file()]
    if missing:
        store = paths.data_root('demos') / paths.CURRENT
        raise MissingInput(f"{config.name}: demos {missing} are not in {folder} (the demos data: this checkout's "
                           f"{paths.legacy_data('demos')} while it exists, else the store's current snapshot named by "
                           f"{store})")
    groups = demos.get('groups')
    return files, float(demos['coeff']), (list(groups) if groups is not None else None)

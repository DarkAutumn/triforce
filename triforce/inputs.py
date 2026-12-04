"""The declared inputs of a task and the checks that each is there (round 40, the owner: a run's input that resolves
to nothing is an error that names where it looked, never "none"; where none is a legitimate recipe, the task file
declares it, so absence and "none" can be told apart).

A task (``specialists/<name>.yaml`` or an experiment's yaml) declares:

- ``start_states``: globs of seed states; **every glob must match at least one file** (``check_start_states``: a
  glob that matched nothing was dropped and the family trained on the others).
- ``harvested_fraction`` > 0: harvested start states the resets draw; **the family's harvested dir must hold some
  of its namespaces** (``check_harvested``; the native pool refuses too, at build and when a file goes missing under
  a running pool), **and be a harvest it may draw** (2.0.3.0, ``triforce.arrivals``: of the model ``arrivals_from``
  names, of its route, validated against today's route, walk and state format; M2, M3).
- ``ram_randomization.chain_hp`` / ``chain_bombs`` > 0 with ``arrivals_from`` naming a model (2.0.3.0): the seed
  resets draw hearts and bombs from the fitted table; **the namespace's table must be fitted from that model on
  today's route's steps** (``check_arrival_table``: before the refit such a task drew nothing from it without a word),
  **and every seed door with fewer than ``MIN_CHAIN_SAMPLES`` arrivals there is declared**, by the table
  (``provenance.mapping.unfitted``: after a route change) or by the task (``ram_randomization.fallback_doors``).
- ``curriculum.enabled``: a track for **every seed state, except those ``curriculum.untracked`` declares** (globs of
  state names; ``check_curriculum``: a seed state without a track trained without one, seen only in ``run.json``).
- ``demos: {files, coeff[, groups]}``: demonstration files the trainings clone; **every file must be in the demos data
  folder**
  (``task_demos``: ``paths.data_dir('demos')``, the checkout's ``target/demos`` while it has one, else the store's
  current snapshot).

The entry points call these before they wait for their turn (``triforce train``, ``triforce evaluate``, the lab's
trainer; ``task_demos`` the two trainers); a failure raises ``MissingInput`` and the tool exits 2 with its message.
Locations come from the config and ``triforce.paths`` only."""

import fnmatch
import json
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
    return f"the states of routes {routes}" if routes else "every route's states"


def check_harvested(config, states_dir=None) -> list[str]:
    """The harvested start states the family draws (``harvested_fraction`` > 0; none drawn: []); raises
    ``MissingInput`` when it draws them and its harvested dir holds none of its namespaces, or (2.0.3.0) when the
    harvest is not one it may draw (``arrivals.harvest_problems`` of the folder the family's states are in: the
    harvest of another model than the task's ``arrivals_from``, of another route, or last validated against another
    route, walk or state format than this checkout's; a task that names a model also needs the harvest to say what it
    is of, its ``harvest.json``)."""
    if config.harvested_fraction <= 0:
        return []
    found = config.resolve_harvested_states(states_dir)
    folder = config.harvested_dir(states_dir)
    if not found:
        raise MissingInput(f"{config.name} draws {config.harvested_fraction:.0%} of its resets from harvested start "
                           f"states and {folder} holds none ({_routes(config)}){_where('harvested', folder)}")
    from .arrivals import harvest_problems  # pylint: disable=import-outside-toplevel
    problems = harvest_problems(Path(folder).parent, config.arrivals_from, config.to_dict().get('state_routes'))
    if problems:
        raise MissingInput(f"{config.name} draws {config.harvested_fraction:.0%} of its resets from harvested start "
                           f"states it may not draw: {'; '.join(problems)}")
    return found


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
    for seed in sorted(_stem(p) for p in config.resolve_start_states(states_dir)):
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
            named_door = _native.state_name(seed)
            if named_door is None:
                continue
            door = door_name(*named_door)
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
    return fallback


def small_harvested_entries(found: list[str]) -> dict[str, int]:
    """The harvested room entries of ``found`` the pool leaves out (``env::start_states::MIN_HARVESTED_ENTRY``, round
    42: every entry gets an equal share of the harvested resets, so a handful of recovery states would take as much as
    a thousand): entry stem -> its count, while some entry has at least that many."""
    counts = Counter((_native.state_namespace(path), _native.state_name(path)) for path in found)
    if not any(n >= _native.MIN_HARVESTED_ENTRY for n in counts.values()):
        return {}
    stems = {}
    for (ns, name), n in sorted(counts.items(), key=str):
        if n < _native.MIN_HARVESTED_ENTRY:
            stem = 'unnamed' if name is None else (
                f"{name[0]}_{name[1]:02x}{'cave' if name[2] else name[3][0].lower()}"
                + (f'_v{name[4]}' if name[4] > 1 else ''))
            stems[(f'{ns}_' if ns else '') + stem] = n
    return stems


def untracked(config) -> list[str]:
    """``curriculum.untracked``: the globs of the seed states the task declares to train without a track."""
    return list(config.to_dict()['curriculum'].get('untracked') or [])


def track_starts(trajectories) -> dict[str, str]:
    """Track name -> the seed state it was explored from (``<trajectories>/<track>/trajectory.json``
    ``start_state``), as the native curriculum loads them."""
    starts = {}
    for meta in sorted(Path(trajectories).glob('*/trajectory.json')):
        start = json.loads(meta.read_text(encoding='utf-8')).get('start_state')
        starts[meta.parent.name] = _stem(str(start)) if start else meta.parent.name
    return starts


def declaration(missing, seeds) -> list[str]:
    """``curriculum.untracked`` globs covering exactly ``missing`` among ``seeds`` (a room entry's chains ``x_0``,
    ``x_1``, ``x_2`` as one ``x_[0-9]`` when none of them has a track), for the refusal's message."""
    out = set()
    for name in missing:
        glob = re.sub(r'_\d+$', '_[0-9]', name)
        out.add(glob if set(fnmatch.filter(seeds, glob)) <= set(missing) else name)
    return sorted(out)


def check_curriculum(config, trajectories, states_dir=None) -> dict:
    """The curriculum's tracks (name -> seed state); raises ``MissingInput`` when ``trajectories`` holds no track,
    or a seed state of the task has no track and ``curriculum.untracked`` does not declare it."""
    starts = track_starts(trajectories)
    if not starts:
        raise MissingInput(f"{config.name}: the curriculum is on and {trajectories} holds no track "
                           f"(<track>/trajectory.json){_where('trajectories', trajectories)}")
    seeds = sorted(_stem(p) for p in config.resolve_start_states(states_dir))
    declared = untracked(config)
    have = set(starts.values())
    missing = [s for s in seeds if s not in have and not any(fnmatch.fnmatchcase(s, g) for g in declared)]
    if missing:
        raise MissingInput(f"{config.name}: {len(missing)} of {len(seeds)} seed states have no curriculum track in "
                           f"{trajectories} and the task does not declare them: {missing}. Explore them, or add to "
                           f"the task's curriculum.untracked: {declaration(missing, seeds)}")
    return starts


def check_task(config, states_dir=None, trajectories: Optional[str] = None) -> dict[str, str]:
    """Every input a training of ``config`` declares (``trajectories``: its curriculum's folder, None without one).
    Returns the seed doors that keep the hp and bombs draws, with why (``check_arrival_table``)."""
    check_start_states(config, states_dir)
    check_harvested(config, states_dir)
    fallback = check_arrival_table(config, states_dir)
    if trajectories is not None:
        check_curriculum(config, trajectories, states_dir)
    return fallback


def task_demos(config) -> tuple[list[Path], Optional[float], Optional[list[str]]]:
    """The task's ``demos:`` as (files, coeff, groups) (none declared: ([], None, None); ``groups``: one group name a
    file, None when the task names none): each name under the demos data folder (``paths.data_dir('demos')``);
    raises ``MissingInput`` naming both places the rule looks (the checkout's folder, the store's current snapshot)
    when a file is not there."""
    demos = config.to_dict().get('demos')
    if not demos:
        return [], None, None
    folder = paths.data_dir('demos')
    files = [folder / name for name in demos['files']]
    missing = [name for name, path in zip(demos['files'], files) if not path.is_file()]
    if missing:
        store = paths.data_root('demos') / paths.CURRENT
        raise MissingInput(f"{config.name}: demos {missing} are not in {folder} (the demos data: this checkout's "
                           f"{paths.legacy_data('demos')} while it exists, else the store's current snapshot named by "
                           f"{store})")
    groups = demos.get('groups')
    return files, float(demos['coeff']), (list(groups) if groups is not None else None)

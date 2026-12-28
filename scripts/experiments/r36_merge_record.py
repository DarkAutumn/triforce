"""Stage 2's recording (rounds 36-38; round 40's generation, docs/lab.md "Stage 2: one network from its teachers"):
teacher-labelled data for every policy key a student learns, with the hit labels its hit head trains on.

    python scripts/experiments/r36_merge_record.py --out DIR --group walkers --teacher-group walkers=NAME/RUN \\
        --try-others 4:0.25 [--sources resets entries rooms] [--decisions 20480] [--student CKPT] [--dry-run]
    python scripts/experiments/r36_merge_record.py --out DIR --keys zol@d3first stalfos-keese-gel@d3first \\
        --teacher zol=zol/RUN --teacher stalfos-keese-gel=stalfos-keese-gel/RUN --state-route d3first

Recording is a job of the machine's queue (``jobs.require_job``: ``triforce job run ... --timeout 3h --
.venv/bin/python scripts/experiments/r36_merge_record.py ...``; ``--dry-run`` runs anywhere: the plan, every teacher
resolved and checked); the decisions recorded of the total are its progress (``events.progress_job``).

**The keys (the student's tasks).** ``--keys KEY[=YAML]...`` (a family, ``family@route``, or a room slot's
``family@route[ROOM]``; ``=YAML`` the task file, else ``lab.collect.task_yaml``: ``specialists/<route>/<family>.yaml``
where there is one, the route's own task and so its observation switches) and ``--group NAME...`` (every member of a
teacher of ``triforce/groups.yaml``, ``lab.groups``; its route is the default ``--state-route``). Neither: every key of
today's team (round 38), its room slots on ``--state-route`` too.  A room slot's key records its room alone and its
family's keys the family's other rooms (2.0.3.0, ``lab.collect.room_task``: each room's rows are its own teacher's).

**The teachers.** ``--teacher KEY=NET`` names a key's teacher (KEY a policy key, or a family: every requested key of
it but a room slot's, whose teacher its own key names) and ``--teacher-group GROUP=NET`` one teacher for every
requested member of a group. NET is a store run
``FAMILY/RUN``, a run dir, a ``ckpt.pt``, or a team slot ``family@route[:late]`` or ``family@route[ROOM]``
(``train.resolve_warm_start``). ``--teacher-team TEAM`` (2.0.5.0: a store team or spec, ``store.effective_team``, as
``genN-teachers``) names each key no ``--teacher`` or ``--teacher-group`` names by the run TEAM's slot of that very
key plays (``family@route``, a room slot's ``family@route[ROOM]``), so stage 2 records what the teachers' team
plays, every teacher named; a key TEAM has no slot for is an error. Once one teacher is named, every key needs one
(a missing teacher is an error, never today's team's in its place). None named: each key's network of the team in
use on ``--state-route``
(``registry.policy_checkpoint``: a bare key's ``late.<route>`` over its ``promoted``, a room slot's key its room's
run), as round 38 recorded; a key whose family has a room slot in that team is refused without the room's key
(``lab.collect.check_room_slots``). A teacher (and a ``--student``) that reads a block whose
observation switch is off in the task it records on is refused (``lab.recipe.network_reads``: it would read zeros), and
so is one never trained with the split swing offered where the task offers it (``registry.split_problem``: action
schema 5's SPLIT form would be an untrained head's), and a teacher whose checkpoint its health check flags
(``lab.health.check_teachers``: taken after a collapse in one
of the key's rooms), or that has no training metrics to judge, unless ``--allow-unhealthy-teacher KEY`` names it
(``meta.json`` records it; a line a teacher is printed, ``--dry-run`` too).

Per key and source the key's teacher acting on ``--parallel`` envs (``lab.collect.MultiCollector``, ``--actor
teacher``; with ``--student CKPT`` the student acts and the teacher labels its decisions: a correction round), every
row labelled with the teacher's joint log-probs and value and, with ``--try-others K:P``, the look-ahead's verdicts on
K other candidates on a share P of the decisions (the hit labels of ``--aux hit=hit:C``); the arrays are
``lab.record``'s (``record.shard_arrays``), in ``<out>/<key>/<source>/shard-NNNN.npz`` and ``meta.json``:

- ``resets``: the key's task (``--part-yaml DIR``: ``<key>.yaml`` there instead, round 36's old runs' tasks), its own
  hp and item randomisation, on ``--state-route``'s states alone (``lab.collect.parse_families``);
- ``entries``: the family's harvested pre-entry states as the chains bring them (the route's own, ``<route>_*``),
  less every state the bench plays, no randomisation, on the key's task; each state goes to the key that plays its
  route step (``_native.step_policy``: ``family@d3first`` before the magic sword; a state of a room whose room slot's
  key is recorded goes to that key), or with named teachers, when that
  key is not recorded, to the recorded key of its family (a group teacher plays its family's whole route);
- ``starts`` (``--start-kinds KIND...``; 2.1.0.0's second student): the phase starts of those kinds alone (moments inside a
  room, ``env::curriculum`` "Phase starts": 7x0d's ``clock``), for every key whose teacher draws them; a key without any records
  none. The task is the one its teacher trains on (``teacher_task``: ``triforce/groups.yaml``'s, so the way out by the W door
  under the clock ends the visit as a success), the tracks ``--data trajectories=NAME``'s or the pinned snapshot's, each
  start drawn as in the training: with its memory and its room's entry facts, the luck and the hearts drawn;
- ``rooms`` (``--harvest DIR``): the same from an every-room harvest (``eval-chain --harvest DIR
  --harvest-every-room``, ``DIR/<family>/``), less both bench tiers' states. With ``--student`` and the student's own
  harvest it is a correction round on the rooms the student brings itself to, at the hearts it brings.

Seeds ``--seed`` + 1000 · the key's index (+ 300 for starts, + 500 for entries,
+ 700 for rooms): disjoint from the bench's
(360000 + i). The index is the key's place in the team's keys (round 38's), or in the requested keys (``--group``'s
members first, then ``--keys``) when there are any.

``meta.json``: the key, source, rows, seed, the start state of every episode (``start_states_used``), the teacher
(``teacher``: what was named, ``teacher_network``: run, checkpoint SHA-1, architecture, hit head, file,
``teacher_health``: its checkpoint's health, ``lab.health``), the student
likewise, the task (``task``: yaml and effective config with their hashes, ``manifest.task``), the observation
switches it recorded with (``obs``), the data it drew (``data``: seed and harvested states by content,
``manifest.data``), ``try_others``, ``spoil_aid``, and the code and ROM (``manifest.code``, ``manifest.rom``). With
``--state-route`` a source with an episode started outside the route's namespace fails before its ``meta.json`` is
written (``foreign_starts``; round 38 found 1,280 such episodes, ``d2first``'s harvest).

``--spoil-aid`` (off by default) is the spoil aid, a teacher aid and never the full model's (``docs/spoil-aid.md``;
the lead, Dec 22): on a decision with a live weapon bomb, the swings the spoil check says would spoil its catch get
probability 0 in the teacher's labels (the rest renormalised) and, the teacher acting, are not drawn; the student's
observation and mask are unchanged. Shards mark the rows edited (``lab.record.shard_arrays``: ``spoil_vetoed``,
``spoil_mass``, ``spoil_replaced``); ``meta.json``'s ``spoil_aid`` counts them (rows judged, edited, replaced, the
probability taken out, the frames its windows emulated).

``--hit-aid`` (off by default) is the hit aid, another teacher aid (docs/rust-actor.md "In a recording"): the actions
that cost a hit are taken out of the teacher's labels in visits that end well and, the teacher acting, out of its draws,
in every room but ``--hit-aid-plain``'s. ``meta.json``'s ``hit_aid`` counts the rows by door (``count_hits``); ``visits``, in every recording, the visits that ended by door
and ending. **Compare those with a recording without the aid before anything trains on it:** a door whose visits end in
``exit-wrong`` more often is recorded without it."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from triforce import _native, manifest, paths, registry, store
from triforce.events import progress_job
from triforce.inputs import PHASE_KINDS, MissingInput, seed_phase_tracks
from triforce.jobs import require_job, work
from triforce.lab import groups
from triforce.lab.bench import HARVESTED, ROOMS_MANIFEST, ROUTE, load_manifest, team_keys
from triforce.lab.collect import (Family, MultiCollector, Teachers, check_room_slots, data_options, parse_families,
                                  room_task, task_yaml)
from triforce.lab.health import Unhealthy, check_allowed, check_teachers
from triforce.lab.recipe import SWITCH_KEYS, network_reads
from triforce.lab.record import hit_aid_arguments, hit_options, rollout_shards, settled, shard_arrays, start_name
from triforce.lab.teacher.records import door_of
from triforce.lab.train import parse_try_others
from triforce.specialist import load_specialist
from triforce.train import resolve_warm_start

STEPS_PER_ENV = 512


def foreign_starts(used, route: str) -> list:
    """The start states of ``used`` (names or labels) outside ``route``'s start-state namespace, sorted."""
    namespace = _native.route_namespace(route)
    return sorted(s for s in used if _native.state_namespace(s) != namespace)


def step_index() -> dict:
    """(level, room, in_cave, entry, visit) -> the route's step indices with that room entry."""
    index: dict = {}
    for step in _native.route_steps(ROUTE):
        entry = step['entry']
        index.setdefault((step['level'], step['room'], bool(step['in_cave']), entry, step['visit']), []).append(
            step['index'])
    return index


def entry_harvest(data: dict, states_dir: Path) -> Path:
    """The harvest the 'entries' source records from: ``--data harvested=NAME``'s store snapshot (``data_options``),
    else the pool's (``paths.data_dir``: the checkout's folder while it has one, else the store's current snapshot)."""
    if HARVESTED in data:
        return paths.data(HARVESTED, data[HARVESTED])
    return paths.data_dir(HARVESTED, states_dir / HARVESTED)


def entry_states(keys: list[str], harvested: Path, route_only_entries: bool = False,
                 whole_route: bool = False) -> dict:
    """key -> state names (bare) in ``harvested/<family>/`` it plays, less both bench tiers';
    ``route_only_entries``: only the route's own (``d3first_*``), never another route's harvest in their place.  A
    state goes to the key that plays its route step, else to the family's bare key; ``whole_route`` (named teachers:
    a key's teacher plays its family's whole route): else to the family's recorded key of the route."""
    bench = {Path(s).name for m in (load_manifest(), load_manifest(ROOMS_MANIFEST))
             for e in m['entries'] for s in e['states']}
    steps = step_index()
    result: dict = {k: [] for k in keys}
    for family in sorted({registry.split_policy(k)[0] for k in keys}):
        folder = harvested / family
        names = sorted(p.stem for p in folder.glob('*.state')) if folder.is_dir() else []
        routed = [n for n in names if n.startswith(f'{ROUTE}_')]
        for name in routed if route_only_entries else (routed or names):
            if name in bench:
                continue
            key = family
            parsed = _native.state_name(name)
            if routed and parsed is not None:
                level, room, cave, entry, visit = parsed
                found = steps.get((level, room, cave, entry, visit))
                if found:
                    key = _native.step_policy(ROUTE, found[0], family)
                if not cave and registry.room_policy(family, ROUTE, store.room_tag(level, room)) in result:
                    key = registry.room_policy(family, ROUTE, store.room_tag(level, room))   # the room's own key
            if key not in result:
                key = family
            if key not in result and whole_route:
                key = registry.route_policy(family, ROUTE)
            if key in result:
                result[key].append(name)
    return result


def requested_keys(items: list[str], group_names: list[str]) -> tuple[list[str], dict, list]:
    """(keys in order, key -> task yaml named with ``=YAML``, the groups) of ``--keys`` and ``--group``.  A group
    whose family's room another teacher holds (``Group.rooms_elsewhere``, 2.0.6.0: ``darknut`` beside
    ``darknut-5x05``) needs that room's key recorded too, or its room's rows would be the family teacher's."""
    keys, yamls, chosen = [], {}, []
    for name in group_names:
        group = groups.get(name)
        chosen.append(group)
        keys += [k for k in group.members if k not in keys]
    for item in items:
        key, _, path = item.partition('=')
        try:
            key = registry.canonical_policy(key)
        except ValueError as error:
            raise SystemExit(f"--keys {item}: {error}") from None
        if key not in keys:
            keys.append(key)
        if path:
            yamls[key] = path
    for group in chosen:
        lacking = [k for k in group.rooms_elsewhere if k not in keys]
        if lacking:
            raise SystemExit(f"--group {group.name}: {', '.join(lacking)} is another teacher's room; record it too "
                             f"(its group or --keys), or its rows would be {group.name}'s")
    return keys, yamls, chosen


def teacher_task(key: str) -> str:
    """The task file ``key``'s teacher trains on: its group's (``triforce/groups.yaml`` ``tasks``), else the key's own."""
    for group in groups.load().values():
        if key in group.tasks:
            return str(groups.ROOT / group.tasks[key])
    return task_yaml(key)


def phase_starts(key: str, yaml: str, kinds: list, keys: list, args, data: dict):
    """The ``starts`` source of ``key``: its task with the route's tracks, and the names of its phase tracks of ``kinds``
    (none: the key has no such start)."""
    task = load_specialist(yaml)
    drawn = task.to_dict()['curriculum']
    named = drawn.get('phase_kinds') or PHASE_KINDS
    if not drawn.get('phase_starts') or not set(kinds) <= set(named):
        return None, []
    config = parse_families([f'{key}={yaml}'], args.parallel, state_route=args.state_route, others=keys, data=data)[0].config
    curriculum = config.to_dict()['curriculum']
    if not curriculum.get('phase_starts'):              # they are all of another key's rooms (`room_task`)
        return None, []
    config = config.replace(curriculum={**curriculum, 'phase_kinds': list(kinds)})
    return config, sorted(seed_phase_tracks(config, curriculum['trajectories']))


def named_teachers(keys: list[str], teacher: list[str], teacher_group: list[str], team=None) -> dict:
    """key -> what names its teacher (``--teacher KEY=NET``: KEY a requested key or a family, every requested key of
    it; ``--teacher-group GROUP=NET``: every requested member of the group; ``--teacher-team TEAM``: every key neither
    names, by the run of TEAM's slot of that key).  A key named twice, or a name that reaches no requested key, is an
    error; once one is named, every key needs one."""
    named: dict = {}

    def put(key, value, what):
        if key in named and named[key] != value:
            raise SystemExit(f"{what}: {key} already has the teacher {named[key]}")
        named[key] = value

    for item in teacher:
        name, sep, value = item.partition('=')
        if not sep or not name or not value:
            raise SystemExit(f"--teacher {item!r}: KEY=NET (a policy key or a family; a store run FAMILY/RUN, a run "
                             "dir, a checkpoint or a slot family@route[:late] or family@route[ROOM])")
        try:
            name = registry.canonical_policy(name)
        except ValueError as error:
            raise SystemExit(f"--teacher {item}: {error}") from None
        # A family names every requested key of it but its room slots' (a room slot's teacher is named by its key).
        hit = [k for k in keys if k == name or (registry.split_policy(k)[0] == name and store.split_room(k)[1] is None)]
        if not hit:
            raise SystemExit(f"--teacher {item}: {name} is none of the recorded keys {keys}")
        for key in hit:
            put(key, value, f'--teacher {item}')
    for item in teacher_group:
        name, sep, value = item.partition('=')
        if not sep or not name or not value:
            raise SystemExit(f"--teacher-group {item!r}: GROUP=NET")
        hit = [k for k in groups.get(name).members if k in keys]
        if not hit:
            raise SystemExit(f"--teacher-group {item}: no member of {name} is recorded ({keys})")
        for key in hit:
            put(key, value, f'--teacher-group {item}')
    if team is not None:
        try:
            slots = store.effective_team(team)['slots']
        except (store.StoreError, paths.MissingError) as error:
            raise SystemExit(f"--teacher-team {team}: {error}") from None
        unslotted = [k for k in keys if k not in named and k not in slots]
        if unslotted:
            raise SystemExit(f"--teacher-team {team}: no slot for {unslotted}")
        named.update({k: slots[k]['run'] for k in keys if k not in named})
    missing = [k for k in keys if k not in named]
    if named and missing:
        raise SystemExit(f"no teacher named for {missing}: name one for every key (--teacher KEY=NET, "
                         f"--teacher-group GROUP=NET, --teacher-team TEAM), never today's team's in its place")
    return named


def resolve(value: str, root) -> Path:
    """The checkpoint ``value`` names (``train.resolve_warm_start``)."""
    try:
        return Path(resolve_warm_start(value, root))
    except MissingInput as error:
        raise SystemExit(str(error)) from None


def switches_off(network, config) -> list[str]:
    """The observation switches whose blocks ``network`` reads (``lab.recipe.network_reads``) and ``config`` leaves
    off (the blocks would be zeros), as ``obs.<switch> (<keys>)``."""
    reads = network_reads(network)
    obs = config.to_dict()['obs']
    return [f"obs.{switch} ({', '.join(k for k in keys if k in reads)})" for switch, keys in SWITCH_KEYS.items()
            if not obs.get(switch) and any(k in reads for k in keys)]


def record(key: str, config, states_dir, out: Path, rollouts: int, seed: int, teachers: Teachers, envs: int,
           student=None, tried=None, spoil_aid: bool = False, hit_aid: dict | None = None, phases=None) -> dict:
    # pylint: disable=too-many-locals
    out.mkdir(parents=True, exist_ok=True)
    began = time.time()
    curricula = None
    if phases:              # the 'starts' source: every reset from the task's phase tracks of these kinds
        curricula = {key: _native.CurriculumSpec(config.to_dict()['curriculum']['trajectories'], str(out / 'curriculum.json'),
                                                 fraction=0.0, phase_fraction=1.0, phase_kinds=list(phases))}
    collector = MultiCollector([Family(key, config, envs)], out / 'run', STEPS_PER_ENV,
                               0.99, 0.95, seed=seed, states_dir=states_dir, teachers=teachers,
                               actor='teacher' if student is None else 'student', tried=tried, spoil_aid=spoil_aid,
                               hit_aid=hit_aid, curricula=curricula)
    rows = episodes = 0
    used: dict = {}
    # The spoil aid's count (a teacher aid, docs/spoil-aid.md): rows judged, rows edited, draws replaced, the
    # teacher's probability taken out, the most left unjudged on a row, the frames its windows emulated.
    aid = {'judged': 0, 'edited': 0, 'replaced': 0, 'mass': 0.0, 'left_max': 0.0, 'frames': 0}
    visits: dict = {}       # door -> ending -> the visits that ended so
    hit_doors: dict = {}
    try:
        network = teachers.networks[key] if student is None else student
        # The next rollout plays while a shard is written (``lab.record.rollout_shards``, Perf56).
        shards = rollout_shards(collector, network, teachers.device, rollouts)
        for shard, (batch, events) in enumerate(settled(shards) if hit_aid else shards):
            for event in events:
                name = start_name(event['info'])
                used[name] = used.get(name, 0) + 1
                endings = visits.setdefault(door_of(name)[0], {})
                endings[event['info']['ending']] = endings.get(event['info']['ending'], 0) + 1
            arrays = shard_arrays(batch)
            np.savez_compressed(out / f'shard-{shard:04d}.npz', **arrays)
            rows += batch['masks'].shape[0]
            episodes = len(events)
            if 'spoil_vetoed' in arrays:
                aid['judged'] += int((batch['spoil_judged'] != 0).sum())
                aid['edited'] += int((arrays['spoil_vetoed'] != 0).sum())
                aid['replaced'] += int(arrays['spoil_replaced'].sum())
                aid['mass'] += float(arrays['spoil_mass'].astype(np.float64).sum())
                aid['left_max'] = max(aid['left_max'], float(batch['spoil_left'].max()))
                aid['frames'] += int(batch['spoil_frames'].sum())
            if hit_aid:
                count_hits(hit_doors, batch, arrays)
    finally:
        collector.close()
    return {'key': key, 'rows': rows, 'seconds': round(time.time() - began, 1), 'last_rollout_episodes': episodes,
            'seed': seed, 'start_states_used': dict(sorted(used.items())),
            'spoil_aid': {'mode': collector.spoil_aid, **aid} if spoil_aid else None,
            'visits': dict(sorted(visits.items())),
            'hit_aid': {**collector.hit_aid, 'doors': dict(sorted(hit_doors.items()))} if hit_aid else None}


def count_hits(doors: dict, batch: dict, arrays: dict):
    """Adds a shard's rows under the hit aid to ``doors``: door ('': a visit still open at the recording's end) -> its
    ``rows``, those of visits that ``won``, those with a ``refused`` action, ``edited``, ``replaced``, and ``kept`` (won,
    unedited, and the teacher more likely than not to do what was refused: its label still teaches the hit), ``sure``
    (edited, and 2% or less of the teacher was left: its clean actions alone; ``sure_actions``: how many, ``sure_bits``:
    -log2 of its probability on them), ``thin`` (won, and left alone for having one clean action under 0.1% only), the trials'
    ``frames``, and the teacher's probability on what an edit took out (``mass``), on the refused actions of the kept rows
    (``kept_mass``) and on wrong ways out over the edited (``wrong``: none of it is left in the label)."""
    doors_of = {start: '' if start is None else door_of(start)[0] for start in set(batch['visit_start'])}
    names = np.array([doors_of[start] for start in batch['visit_start']])
    refused, teacher = batch['hit_refused'].numpy(), np.exp(batch['teacher_joint'].numpy())
    edited, any_refused = arrays['hit_mass'] > 0, refused.any(axis=1)
    on_refused = np.where(refused, teacher, 0).sum(axis=1)
    kept = arrays['visit_won'] & ~edited & (on_refused > 0.5)
    columns = {'rows': np.ones(len(names), int), 'won': arrays['visit_won'], 'refused': any_refused, 'edited': edited,
               'replaced': arrays['hit_replaced'], 'kept': kept,
               'thin': arrays['visit_won'] & ~edited & batch['hit_sure'].numpy() & batch['hit_clean'].numpy().any(axis=1),
               'sure': arrays['hit_sure'],
               'sure_actions': np.isfinite(arrays['teacher_joint']).sum(axis=1) * arrays['hit_sure'],
               'sure_bits': -np.log2(np.maximum(arrays['hit_kept'], 1e-30)).astype(np.float64) * arrays['hit_sure'],
               'frames': batch['hit_frames'].numpy(),
               'mass': arrays['hit_mass'].astype(np.float64), 'kept_mass': on_refused * kept,
               'wrong': np.where(batch['hit_wrong'].numpy(), teacher, 0).sum(axis=1) * edited}
    for door in np.unique(names):
        counts = doors.setdefault(str(door), dict.fromkeys(columns, 0))
        for column, values in columns.items():
            counts[column] += values[names == door].sum().item()


def main(argv=None):
    # pylint: disable=too-many-locals, too-many-branches, too-many-statements
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', required=True)
    parser.add_argument('--keys', nargs='+', action='extend', default=[], metavar='KEY[=YAML]')
    parser.add_argument('--group', nargs='+', action='extend', default=[], metavar='NAME',
                        help="every member of a teacher of triforce/groups.yaml (lab.groups)")
    parser.add_argument('--teacher', nargs='+', action='extend', default=[], metavar='KEY=NET',
                        help="a key's (or a family's) teacher: a store run FAMILY/RUN, a run dir, a checkpoint, a slot")
    parser.add_argument('--teacher-group', nargs='+', action='extend', default=[], metavar='GROUP=NET',
                        help="one teacher for every recorded member of GROUP")
    parser.add_argument('--teacher-team', default=None, metavar='TEAM',
                        help="every key no --teacher or --teacher-group names: the run of TEAM's slot of that key "
                             "(a store team or spec, as genN-teachers)")
    parser.add_argument('--sources', nargs='*', default=['resets', 'entries'])
    parser.add_argument('--start-kinds', nargs='+', default=[], choices=PHASE_KINDS, metavar='KIND',
                        help=f"the 'starts' source's kinds of phase start ({', '.join(PHASE_KINDS)})")
    parser.add_argument('--part-yaml', default=None,
                        help="dir of <key>.yaml (round 36's old runs' tasks: <family>@d3first.yaml; a bare key's "
                             "own task, <family>.yaml, when the dir has one); default: the key's task "
                             "(lab.collect.task_yaml: specialists/<route>/<family>.yaml where there is one)")
    parser.add_argument('--decisions', type=int, default=20480)
    parser.add_argument('--parallel', type=int, default=10)
    parser.add_argument('--seed', type=int, default=36_100_000)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--student', default=None,
                        help="a network that acts instead of the teachers (a correction round: the teachers label "
                             "its decisions); NET as for --teacher")
    parser.add_argument('--try-others', default=None, metavar='K:P',
                        help="the look-ahead's verdicts on K other candidates on a share P of the decisions (the hit "
                             "head's labels; lab.train's)")
    parser.add_argument('--spoil-aid', action='store_true',
                        help="the spoil aid, a teacher aid (docs/spoil-aid.md; off by default): with a live weapon "
                             "bomb the swings that would spoil it are taken out of the teacher's labels and, the "
                             "teacher acting, out of its draws; shards mark the rows edited, meta.json counts them")
    hit_aid_arguments(parser)
    parser.add_argument('--state-route', default=None, metavar='ROUTE',
                        help="resets on this route's states alone (lab.collect.route_only), entries only its harvest "
                             "(default: the --group's route)")
    parser.add_argument('--data', action='append', default=[], metavar='KIND=NAME',
                        help="read this store snapshot of a data kind (harvested, trajectories): the 'resets' tasks "
                             "as lab.train --data (lab.collect.with_data), the 'entries' from the named harvest")
    parser.add_argument('--harvest', default=None, metavar='DIR',
                        help="an every-room harvest (DIR/<family>/*.state): the 'rooms' source's states")
    parser.add_argument('--allow-unhealthy-teacher', nargs='+', action='extend', default=[], metavar='KEY',
                        help="record these keys with their teachers although their checkpoint's health check flags it "
                             "(triforce.lab.health); recorded in meta.json")
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    hit_aid = hit_options(args)
    states_dir = Path(_native.paths()['states_dir'])
    root = registry.models_root(None)
    keys, yamls, chosen = requested_keys(args.keys, args.group)
    routes = sorted({g.route for g in chosen})
    if args.state_route is None and len(routes) == 1:
        args.state_route = routes[0]
    if any(args.state_route != r for r in routes):
        raise SystemExit(f"--state-route {args.state_route}: the groups play {routes}")
    explicit = bool(keys)
    # The team's room slots (2.0.3.0, last in team_keys) on --state-route alone: each room's rows its own teacher's.
    every = [k for k in team_keys() if store.split_room(k)[1] is None
             or registry.split_policy(k)[1] == args.state_route] if not explicit else keys
    keys = keys or every
    named = named_teachers(keys, args.teacher, args.teacher_group, args.teacher_team)
    if 'rooms' in args.sources and not args.harvest:
        parser.error("the 'rooms' source needs --harvest DIR")
    if ('starts' in args.sources) != bool(args.start_kinds):
        parser.error("the 'starts' source and --start-kinds KIND go together")
    tried = parse_try_others(args.try_others)
    data = data_options(args.data)
    harvested = entry_harvest(data, states_dir)
    entries = entry_states(keys, harvested, args.state_route is not None, bool(named)) \
        if 'entries' in args.sources else {}
    rooms = entry_states(keys, Path(args.harvest), True, bool(named)) if args.harvest else {}
    rollouts = max(1, round(args.decisions / (STEPS_PER_ENV * args.parallel)))
    if not named:
        check_room_slots(keys, root, (), args.state_route)
    teacher_files = {key: resolve(value, root) for key, value in named.items()} if named else {
        key: registry.policy_checkpoint(key, root, args.state_route) for key in keys}
    student_file = resolve(args.student, root) if args.student else None
    try:
        check_allowed(args.allow_unhealthy_teacher, keys)
        teacher_health = check_teachers({key: str(path) for key, path in teacher_files.items()},
                                        args.allow_unhealthy_teacher, 'r36_merge_record', refuse_unjudged=True)
    except Unhealthy as error:
        raise SystemExit(str(error)) from None
    plan, started = [], {}          # started: a key -> its phase tracks of --start-kinds
    for i, key in enumerate(every):
        if key not in keys:
            continue
        family, part = registry.split_policy(key)
        if key in yamls:
            yaml = yamls[key]
        elif args.part_yaml and (part or (Path(args.part_yaml) / f'{key}.yaml').is_file()):
            yaml = str(Path(args.part_yaml) / f'{key}.yaml')
        else:
            yaml = task_yaml(key)
        task = load_specialist(yaml)
        if 'resets' in args.sources:
            base = parse_families([f'{key}={yaml}'], args.parallel, state_route=args.state_route,
                                  curriculum=False, others=keys, data=data)[0].config
            plan.append((key, 'resets', base, yaml, None, args.seed + 1000 * i))
        if 'starts' in args.sources:
            own = yamls.get(key) or teacher_task(key)
            config, tracks = phase_starts(key, own, args.start_kinds, keys, args, data)
            if tracks:
                plan.append((key, 'starts', config, own, None, args.seed + 1000 * i + 300))
                started[key] = tracks
        for source, found, folder, offset in (('entries', entries, harvested, 500),
                                              ('rooms', rooms, Path(args.harvest or '.'), 700)):
            if source in args.sources and found.get(key):
                config = task.replace(start_states=found[key], ram_randomization={}, harvested_fraction=0.0)
                config = room_task(config, key, keys, folder / family)
                plan.append((key, source, config, yaml, str(folder / family), args.seed + 1000 * i + offset))
    if 'starts' in args.sources and not started:
        raise SystemExit(f"--start-kinds {' '.join(args.start_kinds)}: no recorded key draws such a start")
    loaded: dict = {}

    def network_at(path: Path):
        real = str(path.resolve())
        if real not in loaded:
            loaded[real] = registry.load_model(path)
        return loaded[real][0]

    refused = []
    for key, source, config, _, _, _ in plan:
        for role, path in (('teacher', teacher_files[key]), ('student', student_file)):
            off = switches_off(network_at(path), config) if path is not None else []
            if off:
                refused.append(f"{key} {source}: the {role} {path} reads {', '.join(off)}, off in the task")
            split = registry.split_problem(loaded[str(path.resolve())][1], config) if path is not None else None
            if split:
                refused.append(f"{key} {source}: the {role} {path}: {split}")
    if refused:
        raise SystemExit("networks refused (one that would read zeros: turn the switch on in the task, or record with "
                         "another network; one never trained with the split swing: a network trained with it "
                         "offered):\n  " + '\n  '.join(refused))
    for key, source, config, yaml, _, _ in plan:
        obs = config.to_dict()['obs']
        count = len(started[key]) if source == 'starts' else len(config.start_states)
        print(f"[plan] {key} {source}: {count} start states, task {yaml}, teacher "
              f"{named.get(key, '(team)')} = {teacher_files[key]} ({teacher_health[key]['state']}"
              f"{', allowed' if teacher_health[key]['allowed'] else ''}), obs "
              f"{','.join(k for k, v in sorted(obs.items()) if v) or 'none'}", flush=True)
    if args.dry_run:
        return 0
    require_job()
    from triforce.nets.serve import learner_process  # pylint: disable=import-outside-toplevel
    # Its labelling uses the GPU beside the actors' server: the server captures a network's CUDA graphs at its first
    # batch, while nothing else in the process uses the GPU (a key's first rollout: no shard is being labelled),
    # and replays them from then on (as the lab trainer since Nov 25; Perf56: the recording served eagerly with a
    # 5 ms window until then). ``TRIFORCE_SERVE_GRAPHS=0`` serves eagerly.
    learner_process(graphs=True)
    out = Path(args.out)
    per_item = rollouts * STEPS_PER_ENV * args.parallel
    total = len(plan) * per_item
    code, rom = manifest.code(), manifest.rom()
    with progress_job('r36-merge-record', 'eval', total, unit='decisions',
                      work=work(train_steps=total)) as progress:
        student = network_at(student_file).to(args.device).eval() if student_file is not None else None
        student_network = manifest.network(student_file) if student_file is not None else None
        for done, (key, source, config, yaml, sdir, seed) in enumerate(plan, 1):
            target = out / key / source
            if not (target / 'meta.json').is_file():
                teachers = Teachers([key], args.device, root, {key: str(teacher_files[key])})
                meta = record(key, config, sdir, target, rollouts, seed, teachers, args.parallel, student, tried,
                              args.spoil_aid, hit_aid, args.start_kinds if source == 'starts' else None)
                foreign = foreign_starts(meta['start_states_used'], args.state_route) if args.state_route else []
                if foreign:
                    raise SystemExit(f"{key} {source}: {len(foreign)} start states outside {args.state_route}'s "
                                     f"namespace (no meta.json written): {foreign[:5]}")
                meta.update(source=source, states=len(started[key]) if source == 'starts' else len(config.start_states),
                            start_kinds=args.start_kinds if source == 'starts' else None, data_snapshots=data,
                            teacher=named.get(key, str(teacher_files[key])),
                            teacher_network=manifest.network(teacher_files[key]),
                            teacher_health=teacher_health[key],
                            student=args.student, student_network=student_network,
                            try_others=args.try_others, state_route=args.state_route,
                            obs=config.to_dict()['obs'], task=manifest.task(config, yaml),
                            data=manifest.data(config, sdir, config.to_dict()['curriculum']['trajectories']
                                               if source == 'starts' else None), code=code, rom=rom)
                (target / 'meta.json').write_text(json.dumps(meta, indent=2, default=str), encoding='utf-8')
                print(f"[record] {key} {source}: {meta['rows']} rows in {meta['seconds']}s", flush=True)
                del teachers
            progress.update(done * per_item, key=f"{key} {source}")
    return 0


if __name__ == '__main__':
    os.environ.setdefault('PYTHONUNBUFFERED', '1')
    sys.exit(main())

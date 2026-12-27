"""Plays a run or checkpoint from a harvest snapshot's arrivals, and reads the games' own visits of those arrivals
(docs/lab.md "Judging a teacher").

**The play** (``play``; a queue job): every arrival state of the teacher's families in the snapshot
(``~/triforce-shared/data/harvested/<snapshot>/<family>/*.state``: the machine as a whole game of the previous model
brought it to that door, its hearts, bombs, keys and room memory), ``--episodes`` times each from ``--seed``, as
harvested (no reset draw: the task's ``ram_randomization`` is taken out, so both sides of any comparison start from the
same machines), in the team's act mode, clips on.  ``--doors`` / ``--skip-doors`` narrow the arrivals by door
(``7_0d``, ``5_05``: the start of a door's name), ``--families`` by family; a room teacher's run plays its room alone
and a group that gave a room to a room teacher leaves it out (``lab.groups``).  ``--replays`` records every episode
(the bomb read needs them), each with its start state inside.  It writes a read (``records``): ``FAMILY.json``
(``evaluate``'s summary and records), ``rows.json`` and ``read.json``.

**Seeds.**  A family's episodes take the seeds ``seed``, ``seed + 1``, ... in the order of its states' names, so a
second episode of an arrival is another seed, never the same play again, and two reads of the same arrivals at the
same ``--seed`` and ``--episodes`` pair run for run.  Every family starts at ``seed`` again.

**The games' own visits** (``games``; a job): the harvest's manifest names the replays its arrivals were taken from;
each replay's VISIT records give what the game itself did from every arrival kept (frames, the way out, hits), read
without playing anything, into ``games.json`` (``records.load_games``)."""

import json
import os
import re
import time
from pathlib import Path
from typing import Optional

from . import records

SEED = 3000         # the generation's arrival reads (2.0.5.1, 2.0.6.0)


class PlayError(Exception):
    """A play that cannot start (the message says why)."""


def room_prefix(room: str) -> str:
    """A room in the owner's notation as the start of its doors' names (``5x05`` -> ``5_05``, ``ox1e`` -> ``0_1e``)."""
    found = re.fullmatch(r'([o\d])x([0-9a-f]{2})', room.strip().lower())
    if not found:
        raise PlayError(f"{room!r} is not a room (5x05, ox1e)")
    return f"{found.group(1).replace('o', '0')}_{found.group(2)}"


def run_families(run_dir: Path) -> tuple[dict, list]:
    """({family: [door prefixes] or None for all of it}, [door prefixes its group leaves to room teachers]) of the
    run a checkpoint is of: its ``run.json`` families (a room member ``family@route[ROOM]`` plays that room alone),
    and the rooms of its group that other teachers train (``lab.groups``: ``rooms_elsewhere``)."""
    from ... import registry  # pylint: disable=import-outside-toplevel
    from .. import groups     # pylint: disable=import-outside-toplevel
    record = json.loads((Path(run_dir) / 'run.json').read_text(encoding='utf-8'))
    families: dict = {}
    for key in record.get('families') or []:
        room = groups.member_room(key)
        family = registry.split_policy(key.split('[')[0])[0]
        if room is None:
            families[family] = None
        elif families.get(family, []) is not None:
            families.setdefault(family, []).append(room_prefix(room))
    skip = []
    if record.get('group'):
        try:
            skip = [room_prefix(groups.member_room(key)) for key in groups.get(record['group']).rooms_elsewhere]
        except (KeyError, ValueError):
            skip = []
    return families, skip


def doors_wanted(rooms: Optional[list], doors: Optional[list]) -> Optional[list]:
    """The door prefixes to play of a family: ``rooms`` its run's own rooms (None: the whole family), ``doors`` what
    was asked for (None: no narrowing).  None: every door; an empty list: none (the asked doors are not its rooms')."""
    if rooms is None:
        return list(doors) if doors else None
    if not doors:
        return list(rooms)
    return [door for door in doors if door.startswith(tuple(rooms))]


def arrival_states(folder: Path, doors: Optional[list] = None, skip=None) -> list:
    """A family's arrival states in the snapshot (stems, sorted), narrowed by door (``doors_wanted``)."""
    skip = tuple(skip or ())
    stems = sorted(name[:-len('.state')] for name in os.listdir(folder) if name.endswith('.state'))
    kept = []
    for stem in stems:
        door = records.door_of(stem)[0]
        if (doors is None or door.startswith(tuple(doors))) and not (skip and door.startswith(skip)):
            kept.append(stem)
    return kept


def first_of_each_door(stems: list, limit: Optional[int]) -> list:
    """The first ``limit`` arrivals of each door, by name (None: all): a smoke, or a quick look."""
    if not limit:
        return stems
    kept, count = [], {}
    for stem in stems:
        door = records.door_of(stem)[0]
        count[door] = count.get(door, 0) + 1
        if count[door] <= limit:
            kept.append(stem)
    return kept


def play(teacher: dict, harvest: str, out: Path, families: Optional[list] = None, doors: Optional[list] = None,
         skip: Optional[list] = None, episodes: int = 1, seed: int = SEED, replays: bool = False, parallel: int = 8,
         act: Optional[str] = None, route: str = 'd3first', log=print, limit: Optional[int] = None) -> dict:
    """Plays ``teacher`` (``teacher_check.resolve_teacher``) from the arrivals of ``harvest`` into ``out`` and returns
    the read's manifest.  ``limit``: only the first so many arrivals of each door."""
    # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals
    from ... import _native, arrivals, provenance, registry, paths     # pylint: disable=import-outside-toplevel
    from ...evaluate import evaluate_specialist                        # pylint: disable=import-outside-toplevel
    from ...events import write_json_atomic                            # pylint: disable=import-outside-toplevel
    from ...jobs import progress                                       # pylint: disable=import-outside-toplevel
    from ..collect import task_yaml                                    # pylint: disable=import-outside-toplevel
    root = arrivals.set_folder(harvest)
    problems = arrivals.harvest_problems(root, routes=[route])
    if problems:
        raise PlayError('; '.join(problems))
    manifest = arrivals.read_manifest(root) or {}
    own, elsewhere = run_families(Path(teacher['run_dir']))
    if families:
        own = {family: own.get(family) for family in families}
    if not own:
        raise PlayError(f"{teacher['name']}: its run names no family; give --families")
    skip = list(skip or []) + elsewhere
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    act = act or registry.ACT_RULE
    plan = {}
    for family, rooms in own.items():
        folder = root / family
        if not folder.is_dir():
            raise PlayError(f"{root} holds no arrivals of {family}")
        stems = first_of_each_door(arrival_states(folder, doors_wanted(rooms, doors), skip), limit)
        if stems:
            plan[family] = stems
    if not plan:
        raise PlayError(f"no arrival of {', '.join(own)} is left (--doors, --skip-doors) in {root}")
    total = sum(len(stems) for stems in plan.values()) * episodes
    log(f"[teacher play] {teacher['name']} from {root.name}: {sum(len(s) for s in plan.values()):,} arrivals of "
        f"{len(plan)} families x {episodes} = {total:,} episodes from seed {seed}, act {act}; out {out}")
    done, rows, played = 0, [], {}
    progress(0, total, unit='episodes')
    for family, stems in plan.items():
        task = _native.SpecialistConfig.load(task_yaml(f'{family}@{route}')).to_dict()
        task['start_states'] = stems
        task.pop('ram_randomization', None)     # each arrival as harvested: no reset draw on either side
        task['harvested_fraction'] = 0
        task.pop('demos', None)
        config = _native.SpecialistConfig.from_json(json.dumps(task))
        result = evaluate_specialist(config, teacher['checkpoint'], episodes_per_state=episodes, parallel=parallel,
                                     seed=seed, act=act, states_dir=str(root / family), clips='on',
                                     replays=str(out / 'replays' / family) if replays else None, state='embed')
        write_json_atomic(out / f'{family}.json', result)
        found = [records.episode_row(record, family) for record in result['records']]
        rows += found
        played[family] = {'arrivals': len(stems), 'episodes': len(found), 'won': sum(r['success'] for r in found)}
        done += len(found)
        progress(done, total, unit='episodes')
        log(f"[teacher play] {family}: {len(stems):,} arrivals, {len(found):,} episodes, "
            f"{played[family]['won']:,} won")
    known = records.route_doors(route)
    read = {'schema': records.SCHEMA, 'kind': records.KIND, 'teacher': teacher['name'],
            'checkpoint': teacher['checkpoint'], 'checkpoint_sha1': registry.checkpoint_sha1(teacher['checkpoint']),
            'run_dir': teacher['run_dir'], 'code': provenance.code_version(), 'commit': provenance.code_commit(),
            'worktree': str(paths.ROOT), 'route': route, 'act': act, 'seed': seed, 'episodes_per_state': episodes,
            'harvest': {'name': root.name, 'path': str(root), 'model': manifest.get('model'),
                        'played': manifest.get('played')},
            'asked': {'families': families, 'doors': doors, 'skip_doors': skip, 'limit': limit}, 'families': played,
            'replays': replays, 'doors': {door: known[door] for door in sorted({r['door'] for r in rows})
                                          if door in known},
            'written': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    write_json_atomic(out / records.ROWS, rows)
    write_json_atomic(out / records.MANIFEST, read)
    return read


# ------------------------------------------------------------------------------------------------ the games

_WANTED: set = set()        # a pool worker's copy of the arrivals to find (``_want``): never sent with each replay


def _want(wanted: set):
    global _WANTED          # pylint: disable=global-statement
    _WANTED = wanted


def _visits(path: str) -> tuple:
    wanted = _WANTED
    from ... import _native  # pylint: disable=import-outside-toplevel
    try:
        replay = _native.Replay(Path(path).read_bytes())
        seed = int(replay.meta.get('seed') or 0)
        found = {}
        for event in replay.events():
            if event['type'] != 'visit':
                continue
            visit = event['record']
            key = f"{seed}:{visit['index']}"
            if key in wanted:
                found[key] = [int(visit['frames']), visit['outcome'], int(visit.get('hits', 0))]
        return found, None
    except Exception as error:      # pylint: disable=broad-except  # a broken replay is counted, not fatal
        return {}, f"{path}: {error!r}"


def games(harvest: str, out: Path, procs: int = 8, log=print) -> dict:
    """Writes ``out`` (``games.json``): the games' own visit from every arrival state of ``harvest``."""
    from ... import arrivals                    # pylint: disable=import-outside-toplevel
    from ...events import write_json_atomic     # pylint: disable=import-outside-toplevel
    from ...jobs import progress                # pylint: disable=import-outside-toplevel
    import multiprocessing                      # pylint: disable=import-outside-toplevel
    root = arrivals.set_folder(harvest)
    manifest = arrivals.read_manifest(root)
    if manifest is None or not manifest.get('chains'):
        raise PlayError(f"{root}: its {arrivals.MANIFEST} names no replays (`chains`): the games cannot be read")
    wanted = set()
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name != arrivals.INVALID):
        for name in os.listdir(folder):
            game = records.door_of(name[:-len('.state')])[1] if name.endswith('.state') else None
            if game is not None:
                wanted.add(f"{game[0]}:{game[1]}")
    replays = [str(p) for chain in manifest['chains'] for p in sorted(Path(chain['folder']).glob('*.tfreplay'))]
    if not replays:
        raise PlayError(f"{root}: the replays its manifest names are gone "
                        f"({', '.join(c['folder'] for c in manifest['chains'])})")
    log(f"[teacher games] {root.name}: {len(wanted):,} arrivals to find in {len(replays):,} replays")
    visits, errors = {}, []
    with multiprocessing.Pool(max(1, procs), initializer=_want, initargs=(wanted,)) as pool:
        for done, (found, error) in enumerate(pool.imap_unordered(_visits, replays, chunksize=16), 1):
            visits.update(found)
            if error:
                errors.append(error)
            if done % 500 == 0:
                progress(done, len(replays), unit='replays')
    result = {'schema': records.SCHEMA, 'kind': records.GAMES_KIND, 'harvest': root.name,
              'model': manifest.get('model'), 'played': manifest.get('played'), 'replays': len(replays),
              'arrivals': len(wanted), 'missing': len(wanted - set(visits)), 'errors': errors[:20],
              'written': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'visits': dict(sorted(visits.items()))}
    write_json_atomic(Path(out), result)
    log(f"[teacher games] {len(visits):,} of {len(wanted):,} arrivals found, {len(errors)} replays unreadable: {out}")
    return result

#!/usr/bin/env python3
"""Phase starts from the walk (2.0.4.0, T4; docs/decisions.md 2026-12-07 "7x0d's lessons made standing"): the state
at a room's clear, for the rooms with something to do after it (a block to push, stairs, a key or another treasure, a
shutter out), filed as a one-point *phase track* that a task draws at its own share of resets
(``curriculum.phase_starts``, off at 0, the default).

2.0.3.0's Wallmaster teacher killed in 7x0d long before it finished the room (the block W and the stairs after the
clear: 19 of 40 clears, 1 finish at it900): the part of a room after its fight is reached only by winning the fight,
so it trains last and least. A phase start puts Link at the clear from the first iteration.

**Where the clears come from.** The walked door states (``triforce/states``, ``entry_states walk``) and the explorer's
way through each room from them: the family's curriculum tracks (``<trajectories>/<family>/<door>[~...]``: the
explorer's successful path from the door's own seed state, one savestate a decision; a door the task declares
``untracked`` still has its track in the folder and is read the same), or, for a door without a track and with
``--explore N``, the explorer run from the door exactly as the walk runs it (``exact_starts``, the task's own config,
``N`` iterations) and its path written to a scratch folder. Only route steps with ``clear:
true`` (a fight to the end) are looked at. On a path, the clear is the first point with Link in the door's room, a
monster of it seen alive on the path before, and every one dead now with its death sparkle over
(``GameState.room``: ``all_dead``, ``zelda::room_state``'s count, the Bubbles and the guard fires never counted, and no
``enemies_dying``); the path's later points are its proof that the room can be finished from there. A room whose
clear leaves nothing of these to do is skipped:

- ``block``: a push block not yet pushed (``has_push_block``, its push not done);
- ``stairs``: the step leaves by the stairs (routes.yaml ``exit: cave``);
- ``item``: the room's treasure not yet taken (a key, a map, the compass, a heart container ...), unless the route
  leaves it (routes.yaml ``treasure: skip`` or ``refuse``);
- ``shutter``: the door the step leaves by is a shutter (it opens at the clear, and Link walks out through it).

**What is written.** ``<out>/<family>/<door>~phase-clear<k>/0000.state`` (the point's bytes, its saved watch with
it), ``entry.state`` (the path's first point, the room's entry: the entry facts a start inside the room reads, the
bag and the treasure's flag, as a track's first point gives them; the curriculum's ``[0-9]*.state`` glob leaves it
out) and ``trajectory.json``: ``start_state`` (the door), ``success: true``, ``phase: "clear"``, ``after`` (the kinds
above), ``source`` (the track or explore run and the point's index), ``finish`` (the path's decisions after the clear),
``steps: 1``, ``actions: []``. ``k`` numbers the door's sources in order; a door's earlier ``~phase-clear*`` folders
under ``--out`` are removed first. The folder is the input of a trajectories snapshot: a track folder is copied in
beside the family's tracks (``r40_tracks.py compose --add``, whose audit verdicts a phase track ``phase``), never into
``triforce/states``.

**How a training draws them** (``env::curriculum``): ``curriculum.phase_starts: SHARE`` in the task (with the
curriculum enabled) draws a reset from the task's phase tracks (those of its seed states, ``untracked`` or not) with
probability SHARE: a kind alike, then a door of it alike, then one of its tracks; it starts as a track point inside
the room (its bag, kill counters and drop cycle kept, the hearts drawn, its door's route step, the entry facts its
``entry.state``'s); never retired. Logged per room as ``room/<room>/<entry>/phase_episodes`` and
``phase_success_rate`` and ``phase/episodes``, ``phase/success_rate`` (``triforce.metrics``).

    triforce job run --agent A --task T --subtask phase --desc 'phase starts' --priority 1 --timeout 30m -- \\
        .venv/bin/python scripts/phase_starts.py --family wallmaster@d3first [KEY ...] [--route d3first] \\
        [--trajectories DIR] [--doors GLOB ...] [--explore N] --out DIR [--json FILE]

Prints a line a door: the clears written and their kinds, or why none (no track, no fight, nothing after the clear,
no clear on the path).
"""
import argparse
import fnmatch
import json
import shutil
import sys
import tempfile
from pathlib import Path

PHASE = 'clear'
PHASE_TAG = f'~phase-{PHASE}'
ENTRY_FILE = 'entry.state'          # env::curriculum::PHASE_ENTRY_FILE


def door_steps(route: str) -> dict:
    """Door state stem (``d3first_7_0dw_0``) -> its route step, for every chain of every step."""
    from triforce.entry_states import route_chains, route_steps  # pylint: disable=import-outside-toplevel
    chains = route_chains(route)
    out = {}
    for step in route_steps(route):
        for chain in chains:
            out[step.filename(chain)[:-len('.state')]] = step
    return out


def after_clear(room: dict, step) -> list:
    """What the room still asks of Link at a clear (the module's kinds), in a fixed order."""
    kinds = []
    if room['has_push_block'] and not room['push_block_done']:
        kinds.append('block')
    if step.exit == 'cave':
        kinds.append('stairs')
    if room['has_item'] and not room['item_taken'] and step.treasure not in ('skip', 'refuse'):
        kinds.append('item')
    if room['doors'].get(step.exit) == 'shutter':
        kinds.append('shutter')
    return kinds


def read_point(game, path: Path):
    """(full location, room facts) of a path's savestate, as loaded exactly (no draw)."""
    state = game.load(str(path), randomize_rng=False, controllable=True)
    return tuple(state.full_location), state.room


def find_clear(game, points: list, step):
    """(index, after kinds) of the path's clear, or (None, why): the first point after a monster of the room was seen
    alive where none is left and none is still in its death sparkle (the last kill's sparkle over)."""
    where = (step.level, step.room, step.in_cave)
    seen = False
    for index, point in enumerate(points[:-1]):
        here, room = read_point(game, point)
        if here != where:
            return None, f'left the room at point {index} before the clear'
        if not room['all_dead']:
            seen = True
        elif seen and room['enemies_dying'] == 0:
            kinds = after_clear(room, step)
            return (index, kinds) if kinds else (None, 'nothing after the clear')
    return None, 'no clear on the path' if seen else 'no monster alive on the path (no fight)'


def door_paths(folder: Path, door: str) -> list:
    """(track name, its point files) of every successful ordinary track of ``folder`` explored from ``door``."""
    out = []
    for meta_path in sorted(folder.glob('*/trajectory.json')):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        start = Path(str(meta.get('start_state') or '')).name
        start = start[:-len('.state')] if start.endswith('.state') else start
        points = sorted(meta_path.parent.glob('[0-9]*.state'))
        if start == door and meta.get('success') is True and 'phase' not in meta and len(points) > 2:
            out.append((meta_path.parent.name, points))
    return out


def explore_path(config, door: str, step, iterations: int, scratch: Path, seed: int):
    """The explorer's way through the door's room from its walked state, as the walk runs it (``exact_starts``, the
    step's kills: ``RouteStep.planned_kills``, every monster for a fight to the end): (name, point files) or None."""
    from triforce import _native  # pylint: disable=import-outside-toplevel
    from triforce.paths import STATES_DIR  # pylint: disable=import-outside-toplevel
    explorer = _native.Explorer(config, seed=seed, states_dir=str(STATES_DIR), exact_starts=True)
    result = explorer.explore(door, iterations, 25, max(300, iterations // 10), **step.planned_kills())
    if not result.success:
        return None
    out = scratch / door
    if not explorer.write(result, out):
        return None
    return f'explore seed {seed} ({result.iterations} iterations)', sorted(out.glob('[0-9]*.state'))


def clear_old(out: Path, door: str):
    """Removes the door's phase tracks of an earlier run under ``out``."""
    for track in out.glob(f'{door}{PHASE_TAG}*'):
        shutil.rmtree(track)


def write_phase(out: Path, door: str, k: int, points: list, index: int, kinds: list, source: dict) -> Path:
    """The phase track ``<door>~phase-clear<k>``: point ``index`` of ``points`` as its ``0000.state``, the path's first
    point as its ``entry.state``."""
    track = out / f'{door}{PHASE_TAG}{k}'
    track.mkdir(parents=True)
    shutil.copyfile(points[index], track / '0000.state')
    shutil.copyfile(points[0], track / ENTRY_FILE)
    meta = {'start_state': door, 'success': True, 'phase': PHASE, 'after': kinds, 'steps': 1, 'actions': [],
            'source': source,
            'crafted': f"phase start (scripts/phase_starts.py): the clear of {door}'s room on {source['path']}, "
                       f"point {source['index']}; after it: {', '.join(kinds)}"}
    (track / 'trajectory.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    return track


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', maxsplit=1)[0])
    parser.add_argument('--family', nargs='+', action='extend', required=True, metavar='KEY',
                        help="policy keys (wallmaster@d3first): each one's task yaml (lab.collect.task_yaml) and seed "
                             "states")
    parser.add_argument('--route', default='d3first')
    parser.add_argument('--trajectories', default=None,
                        help="the trajectories root (<root>/<family>/<track>); default: paths.data_dir('trajectories')")
    parser.add_argument('--doors', nargs='*', default=None, metavar='GLOB', help="only these door states")
    parser.add_argument('--explore', type=int, default=0, metavar='N',
                        help="explore a door without a track for N iterations (0: skip such doors)")
    parser.add_argument('--seed', type=int, default=0, help="the explorer's seed (with --explore)")
    parser.add_argument('--out', required=True, help="root the phase tracks are written under (<out>/<family>/...)")
    parser.add_argument('--json', default=None, help="write every door's result here")
    args = parser.parse_args(argv)

    from triforce import _native, paths  # pylint: disable=import-outside-toplevel
    from triforce.lab.collect import task_yaml  # pylint: disable=import-outside-toplevel
    from triforce.paths import STATES_DIR  # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist  # pylint: disable=import-outside-toplevel

    steps = door_steps(args.route)
    game = _native.Game(seed=0, states_dir=str(STATES_DIR))
    root = Path(args.trajectories) if args.trajectories else Path(paths.data_dir('trajectories'))
    rows = []
    with tempfile.TemporaryDirectory(prefix='phase-starts-') as tmp:
        for key in args.family:
            config = load_specialist(task_yaml(key))
            folder = root / config.name
            out = Path(args.out) / config.name
            doors = sorted(Path(p).stem for p in config.resolve_start_states(None))
            doors = [d for d in doors if d in steps and (args.doors is None
                                                         or any(fnmatch.fnmatchcase(d, g) for g in args.doors))]
            for door in doors:
                step = steps[door]
                row = {'family': key, 'door': door, 'written': [], 'skipped': []}
                rows.append(row)
                if step.clear is not True:
                    row['skipped'].append(f'route step {step.index} is no fight to the end (clear: {step.clear})')
                    print(f"{key} {door}: {row['skipped'][-1]}", flush=True)
                    continue
                sources = door_paths(folder, door)
                if not sources and args.explore:
                    found = explore_path(config, door, step, args.explore, Path(tmp) / config.name, args.seed)
                    sources = [found] if found else []
                    if not found:
                        row['skipped'].append(f'the explorer found no way in {args.explore} iterations')
                if not sources and not row['skipped']:
                    row['skipped'].append(f'no track in {folder}' + ('' if args.explore else ' (no --explore)'))
                clear_old(out, door)
                for k, (name, points) in enumerate(sources):
                    index, kinds = find_clear(game, points, step)
                    if index is None:
                        row['skipped'].append(f'{name}: {kinds}')
                        continue
                    source = {'path': name, 'index': index, 'finish': len(points) - index}
                    track = write_phase(out, door, k, points, index, kinds, source)
                    row['written'].append({'track': track.name, 'after': kinds, **source})
                for written in row['written']:
                    print(f"{key} {door}: {written['track']} at point {written['index']} of {written['path']} "
                          f"({written['finish']} decisions to the end); after: {', '.join(written['after'])}",
                          flush=True)
                for why in row['skipped']:
                    print(f"{key} {door}: none: {why}", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding='utf-8')
    written = sum(len(r['written']) for r in rows)
    print(f"{written} phase starts written for {sum(bool(r['written']) for r in rows)} of {len(rows)} doors "
          f"under {args.out}", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

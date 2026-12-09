#!/usr/bin/env python3
"""2.0.4.0 (Stage1Prep): which of a trajectories snapshot's ``d3first`` tracks still play on this checkout's code.

    python scripts/experiments/r44_track_replay.py run --trajectories DIR --out FILE.json [--family F ...]
        [--parallel 8]
    python scripts/experiments/r44_track_replay.py table FILE.json [--base FILE.json]

A track is the explorer's recorded play: ``0000.state`` (the session after the explorer's reset), an action a
decision, and the ``NNNN.state`` before each (``env::explore::Explorer::write``). ``run`` plays it again **exactly**
as the explorer did: the family's ``d3first`` task (``lab.collect.task_yaml``) on the explorer's config (no
``ram_randomization``, clips on: ``env::explore::explore_config``), reset at the track's seed state with
``exact_starts`` (its route and step), then ``Env.restore`` of the track's ``0000.state`` (the machine, its watch, the
RNG as recorded), then the track's actions one by one. Nothing is redrawn, so on the code that made the track it
plays decision for decision as recorded; where today's code differs the replay says where:

- **masked**: decisions whose recorded action today's mask leaves out (``ActionMask.is_allowed``; the replay goes on
  executing it, ``strict_actions=False``, to see the rest);
- **diverged**: the first decision whose machine RAM differs from the track's ``NNNN.state`` (an executor, cheat or
  any game-side change; the masks and the rewards never move the machine);
- **ending**: what the replay ended in against the track's own (``success`` when in the task's ``success`` endings).

A track is **valid** when it ends in one of the task's successes with no masked decision. Phase tracks (one point
inside the room, T4) are not replayed. Run it on the code that made the tracks too (``--base``): what diverges there
is the replay, not the change. Every command that plays is a job of the machine's queue (``jobs.require_job``).
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROUTE = 'd3first'


def tracks_under(root: Path, families: list) -> list:
    """(family, track folder, its trajectory.json) of every backward ``d3first`` track under ``root``."""
    out = []
    for meta_path in sorted(root.glob('*/*/trajectory.json')):
        family = meta_path.parent.parent.name
        if families and family not in families:
            continue
        meta = json.loads(meta_path.read_text())
        start = Path(str(meta.get('start_state', ''))).name.removesuffix('.state')
        if start.startswith(f'{ROUTE}_') and meta.get('phase') is None:
            out.append((family, str(meta_path.parent), start))
    return out


def ram_of(game, snapshot_type, path: Path) -> bytes:
    return bytes(game.restore(snapshot_type.from_state_file(path.read_bytes())).ram)


_ENVS: dict = {}


def env_for(family: str):
    """The explorer's env of ``family``'s task (one a worker, reused)."""
    if family not in _ENVS:
        from triforce import _native                                   # pylint: disable=import-outside-toplevel
        from triforce.lab.collect import task_yaml                     # pylint: disable=import-outside-toplevel
        from triforce.specialist import load_specialist                # pylint: disable=import-outside-toplevel
        task = task_yaml(f'{family}@{ROUTE}')
        fields = json.loads(json.dumps(load_specialist(task).to_dict()))
        clips = dict(fields.get('clips') or {})
        clips['off_share'] = 0.0
        fields.update(ram_randomization={}, clips=clips, harvested_fraction=0.0, harvested_states=None)
        config = _native.SpecialistConfig.from_json(json.dumps(fields))
        env = _native.Env(config, strict_actions=False, explicit_starts=True, exact_starts=True)
        _ENVS[family] = (env, set(fields.get('success') or []), task)
    return _ENVS[family]


def replay(job: tuple) -> dict:
    from triforce import _native                                       # pylint: disable=import-outside-toplevel
    from triforce.actions import Action, ActionMask                    # pylint: disable=import-outside-toplevel
    family, folder, start = job
    folder = Path(folder)
    meta = json.loads((folder / 'trajectory.json').read_text())
    actions = meta['actions']
    row = {'family': family, 'track': folder.name, 'start_state': start, 'steps': len(actions),
           'recorded_ending': meta.get('ending'), 'recorded_success': meta.get('success')}
    try:
        env, success, task = env_for(family)
        row['task'] = Path(task).name
        game = _ENVS.get('_game')
        if game is None:
            game = _ENVS['_game'] = _native.Game(seed=0)
        env.reset(seed=0, options={'start_state': start})
        env.restore(_native.Snapshot.from_state_file((folder / '0000.state').read_bytes()), start)
        masked, diverged, ending, played = [], None, 'actions ran out', 0
        for index, text in enumerate(actions):
            if index and diverged is None:
                saved = folder / f'{index:04d}.state'
                if saved.is_file() and bytes(env.state.ram) != ram_of(game, _native.Snapshot, saved):
                    diverged = index
            if not ActionMask.from_flat(env.mask).is_allowed(Action.parse(text)):
                masked.append([index, text])
            _, _, terminated, truncated, info = env.step(text)
            played = index + 1
            if terminated or truncated:
                ending = info.get('ending') or ('truncated' if truncated else '?')
                break
        row.update(masked=masked, diverged=diverged, ending=ending, played=played,
                   success=ending in success, valid=ending in success and not masked)
    except Exception as error:      # noqa: BLE001  a track the env cannot play is itself the finding
        row.update(error=f'{type(error).__name__}: {error}', valid=False, success=False)
    return row


def run(args) -> int:
    from triforce import jobs                                          # pylint: disable=import-outside-toplevel
    import triforce                                                    # pylint: disable=import-outside-toplevel
    jobs.require_job()
    root = Path(args.trajectories)
    work = tracks_under(root, args.family)
    rows = []
    with ProcessPoolExecutor(max_workers=args.parallel) as pool:
        for done, row in enumerate(pool.map(replay, work, chunksize=4), 1):
            rows.append(row)
            if done % 25 == 0 or done == len(work):
                print(f'[r44_track_replay] {done}/{len(work)} tracks', file=sys.stderr, flush=True)
    out = {'trajectories': str(root.resolve()), 'checkout': str(Path(triforce.__file__).resolve().parent.parent),
           'tracks': rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f'wrote {args.out}: {len(rows)} tracks, {sum(r["valid"] for r in rows)} valid')
    return 0


def verdict(row: dict) -> str:
    if 'error' in row:
        return 'error'
    if row['valid']:
        return 'valid' if row['diverged'] is None else 'valid-moved'
    if row['masked'] and row['success']:
        return 'masked'
    return 'masked-fails' if row['masked'] else 'fails'


def table(args) -> int:
    data = json.loads(Path(args.file).read_text())
    base = {}
    if args.base:
        base = {(r['family'], r['track']): r for r in json.loads(Path(args.base).read_text())['tracks']}
    by_family = defaultdict(Counter)
    for row in data['tracks']:
        by_family[row['family']][verdict(row)] += 1
    kinds = ('valid', 'valid-moved', 'masked', 'masked-fails', 'fails', 'error')
    print(f"{data['checkout']} on {data['trajectories']}\n")
    print('| family | tracks | ' + ' | '.join(kinds) + ' |')
    print('|---|---:|' + '---:|' * len(kinds))
    total = Counter()
    for family in sorted(by_family):
        c = by_family[family]
        total.update(c)
        print(f"| {family} | {sum(c.values())} | " + ' | '.join(str(c[k]) for k in kinds) + ' |')
    print(f"| **all** | {sum(total.values())} | " + ' | '.join(str(total[k]) for k in kinds) + ' |\n')
    print('Not valid (masked: first masked decisions; diverged: first decision off the record):\n')
    for row in data['tracks']:
        v = verdict(row)
        if v in ('valid', 'valid-moved'):
            continue
        b = base.get((row['family'], row['track']))
        was = f"; base: {verdict(b)}" if b else ''
        detail = row.get('error') or (f"ending {row['ending']} (recorded {row['recorded_ending']}) at "
                                      f"{row['played']}/{row['steps']}, diverged {row['diverged']}, masked "
                                      f"{len(row['masked'])}: {row['masked'][:3]}")
        print(f"- {v}: {row['family']} `{row['track']}`: {detail}{was}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    p.add_argument('--trajectories', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--family', nargs='*', default=[])
    p.add_argument('--parallel', type=int, default=8)
    p = sub.add_parser('table')
    p.add_argument('file')
    p.add_argument('--base', default=None)
    args = parser.parse_args(argv)
    return run(args) if args.cmd == 'run' else table(args)


if __name__ == '__main__':
    sys.exit(main())

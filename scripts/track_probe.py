#!/usr/bin/env python3
"""Can every curriculum track be finished from every stage the curriculum starts it at (docs/training-preflight.md)?

A curriculum track starts its episodes one stride before its end (``stride = ceil(length / stages)``) and moves a
stride earlier only once that stage succeeds (``env::curriculum``). A stage the task's own judge fails whatever Link
does (round 41: a start after the cave's heart container was judged a wrong exit) leaves the track at that stage for
the whole run, and its episodes starve the family's other starts. This plays each stage as the curriculum starts it
(a curriculum of the track alone with its point set to the stage, ``fraction=1.0``: the env draws the index inside the
stride as training does) and then the track's own remaining actions, on the task's env, with ``--seeds`` seeds; the
start is checked to be the track's own (a complete track falls back to the seed pool, which once misled a probe).

Each stage is **finished** (some seed ended in one of the task's `success` endings), **refused** (every seed was
ended by the task's judge without a death: a wrong exit, a timeout, an ending the room declares; the judge or the
track is wrong there, round 41's caves were this), or **inconclusive** (some seed died or ran out of the track's
actions: the reset's random numbers moved the monsters, and a replayed fight can miss or die). Refused stages are
listed one by one, the track's first stage (where the curriculum starts it) marked: refused there, the track never
moves. Inconclusive ones are counted; rerun a task with more `--seeds` to read them.

Read-only (a temp folder per worker holds one link and the progress file). Run it from the checkout that will train
(its tasks, tracks and code), through the queue:

    triforce job run --agent A --task T --subtask tracks --desc '...' --timeout 60m -- \\
      .venv/bin/python scripts/track_probe.py [--family KEY ...] [--seeds 2] [--parallel 8] [--out FILE]
"""

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

ROUTE = 'd3first'


def tracks_of(key: str, trajectories: Optional[str] = None) -> tuple:
    """(the task's yaml, its curriculum stages, the key's route's tracks of its curriculum folder, or of the one under
    ``trajectories``: a folder not installed yet) for a policy key; no
    tracks when its curriculum is off. Phase tracks (2.0.4.0, T4: one point inside the room, no stages) are not
    probed: their point is a recorded path's, which finished the room from it (``scripts/phase_starts.py``)."""
    from triforce import paths                                # pylint: disable=import-outside-toplevel
    from triforce.lab.collect import task_yaml                # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist           # pylint: disable=import-outside-toplevel
    yaml = task_yaml(key)
    config = load_specialist(yaml).to_dict()
    curriculum = config.get('curriculum') or {}
    if not curriculum.get('enabled'):
        return yaml, 0, []
    source = Path(trajectories) / config['name'] if trajectories else \
        Path(curriculum.get('trajectories') or paths.data_dir('trajectories') / config['name'])
    route = key.partition('@')[2] or ROUTE
    found = []
    for meta in sorted(source.glob('*/trajectory.json')):
        data = json.loads(meta.read_text())
        start = Path(data.get('start_state', '')).stem
        if start.startswith(f'{route}_') and data.get('phase') is None:
            found.append(str(meta.parent))
    return yaml, int(curriculum.get('stages') or 10), found


def probe(job: tuple) -> dict:
    """One track's stages, each played ``seeds`` times as the curriculum starts it."""
    from triforce import _native                              # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist           # pylint: disable=import-outside-toplevel
    key, yaml, track, stages, seeds = job
    track = Path(track)
    actions = json.loads((track / 'trajectory.json').read_text())['actions']
    length = len(actions)
    stride = max(1, math.ceil(length / stages))
    config = load_specialist(yaml).replace(harvested_fraction=0.0)      # every start is the track's
    success = set(config.to_dict().get('success') or [])
    work = Path(tempfile.mkdtemp(prefix='track-probe-'))
    (work / 'tracks').mkdir()
    os.symlink(track, work / 'tracks' / track.name)
    progress = work / 'curriculum.json'
    stages_out = []
    try:
        point = length - stride
        while point > 0:
            results = []
            for seed in range(seeds):
                progress.write_text(json.dumps({track.name: {'length': length, 'point': point, 'attempts': 0,
                                                             'successes': 0, 'stages_passed': 0}}))
                spec = _native.CurriculumSpec(str(work / 'tracks'), str(progress), fraction=1.0, stages=stages)
                env = _native.Env(config, strict_actions=False, curriculum=spec)
                _, info = env.reset(seed=seed)
                start = Path(str(info.get('start_state', '')))
                if start.parent.name != track.name:
                    results.append('not the track')
                    continue
                index = int(start.stem)
                ending = 'actions ran out'
                for action in actions[index:]:
                    _, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        ending = info.get('ending') or '?'
                        break
                results.append(ending)
            finished = any(e in success for e in results)
            refused = not finished and all(e not in ('actions ran out', 'not the track', 'death') for e in results)
            stages_out.append({'point': point, 'results': results,
                               'status': 'finished' if finished else 'refused' if refused else 'inconclusive'})
            point -= stride
    except Exception as error:     # noqa: BLE001  a track the env cannot load is itself the finding
        return {'key': key, 'track': track.name, 'length': length, 'error': f'{type(error).__name__}: {error}'}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {'key': key, 'track': track.name, 'length': length, 'stride': stride, 'stages': stages_out}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--family', nargs='*', default=[], metavar='KEY',
                        help=f"policy keys (default: every specialists/{ROUTE}/*.yaml task with a curriculum)")
    parser.add_argument('--trajectories', help="probe the tracks of this folder, <DIR>/<family>/<track>, in place of the checkout's")
    parser.add_argument('--seeds', type=int, default=2)
    parser.add_argument('--parallel', type=int, default=8)
    parser.add_argument('--out', default=None, help="write the markdown here (default: stdout)")
    args = parser.parse_args(argv)
    import triforce   # pylint: disable=import-outside-toplevel
    checkout = Path(triforce.__file__).resolve().parent.parent
    if Path.cwd().resolve() != checkout:
        raise SystemExit(f"run from {checkout} (this venv's checkout): its tasks and tracks are the ones trained")
    keys = args.family or [f'{p.stem}@{ROUTE}' for p in sorted(Path('specialists', ROUTE).glob('*.yaml'))
                           if not p.stem.startswith('_')]
    jobs = []
    for key in keys:
        yaml, stages, tracks = tracks_of(key, args.trajectories)
        jobs += [(key, yaml, t, stages, args.seeds) for t in tracks]
    by_key = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.parallel) as pool:
        for done, result in enumerate(pool.map(probe, jobs), 1):
            by_key[result['key']].append(result)
            print(f'[track_probe] {done}/{len(jobs)} tracks', file=sys.stderr, flush=True)
    args_given = sys.argv[1:] if argv is None else argv
    shown = [a for i, a in enumerate(args_given) if a != '--out' and (i == 0 or args_given[i - 1] != '--out')]
    out = ['# Curriculum tracks against their own stages', '',
           f"`scripts/track_probe.py {' '.join(shown)}`", '',
           f"{len(jobs)} tracks, {args.seeds} seeds a stage (the module docstring: finished, refused, inconclusive).",
           '', '| task | tracks | stages | finished | refused | inconclusive |', '|---|---:|---:|---:|---:|---:|']
    failing = []
    for key in keys:
        results = by_key.get(key, [])
        stages = [(r, s) for r in results for s in r.get('stages', [])]
        counts = Counter(s['status'] for _, s in stages)
        errors = [r for r in results if 'error' in r]
        out.append(f"| {key} | {len(results)} | {len(stages)} | {counts['finished']} | {counts['refused']} | "
                   f"{counts['inconclusive']} |")
        for r, s in stages:
            if s['status'] == 'refused' or 'not the track' in s['results']:
                first = ' (its first stage)' if s['point'] == r['length'] - r['stride'] else ''
                failing.append(f"- {key} `{r['track']}` (length {r['length']}, stride {r['stride']}): point "
                               f"{s['point']}{first}: {', '.join(s['results'])}")
        failing += [f"- {key} `{r['track']}`: {r['error']}" for r in errors]
    out += ['', '## Refused stages (and starts that were not the track)', ''] + (failing or ['None.']) + ['']
    text = '\n'.join(out) + '\n'
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding='utf-8')
        print(f'wrote {args.out}')
    else:
        sys.stdout.write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())

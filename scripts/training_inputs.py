#!/usr/bin/env python3
"""What a training consumed besides its task's draws (docs/training-preflight.md): the code, the network, the clips
switch, the start states' walk, the curriculum (tracks, declared untracked doors), harvested states, demonstrations,
the ``chain_hp`` table's age, the teachers it held or copied and their health, and the keys it rehearsed.

Read-only. Run it from a generation's checkout (its venv: ``triforce.lab.health`` judges the teachers, r41-int and
later), through the queue (it reads every run's ``metrics.jsonl``):

    triforce job run --express --agent A --task T --subtask inputs --desc '...' --timeout 20m -- \\
      .venv/bin/python scripts/training_inputs.py --preset 2.0.2.0 [--run NAME/RUN ...] [--tree .] [--out FILE]

- ``--run NAME/RUN``: finished store runs, from their ``run.json`` (``manifest``), their code's ``entry_states.json``
  and ``chain_hp`` table (read from git at the recorded commit), and ``triforce.lab.health`` for each teacher
  (``teacher_ids``: the run and iteration it held) and for the run itself.
- ``--tree PATH``: a checkout's ``specialists/<route>/*.yaml`` as they would train now (no teachers: those are the
  command line's; ``lab.train`` prints them and refuses a flagged one).
- ``--preset NAME``: PRESETS' runs (a version's stage-1 ships; 2.0.1.x's PPO arms).
"""

import argparse
import fnmatch
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STORE = Path(os.path.expanduser('~/triforce-shared/runs'))
ROUTE = 'd3first'

PRESETS = {
    # The checkpoints each version's stage 2 copied (round40.md "Stage 2", round41.md "The fourteen ships").
    '2.0.1.0': ['gen1-overworld/s1r2-c2-it000350', 'gen1-walkers/s1r-c2-it000440', 'gen1-darknut/s1r', 'gen1-goriya/s1',
                'gen1-wizzrobe/s1c1368', 'gen1-others/s1r4', 'gen1-rooms/s1r3-c1', 'gen1-boss-manhandla/s1r',
                'gen1-boss-gleeok/s1r-c3', 'gen1-boss-aquamentus/s1r', 'gen1-boss-dodongo/s1r2',
                'gen1-boss-digdogger/s1r3', 'gen1-boss-gohma/s1r', 'gen1-ganon/s1r'],
    '2.0.2.0': ['gen2-overworld/s1b', 'gen2-walkers/s1', 'gen2-darknut/s1', 'gen2-goriya/s1', 'gen2-wizzrobe/s2',
                'gen2-others/s1-c1', 'gen2-rooms/s1', 'gen2-boss-manhandla/s1', 'gen2-boss-gleeok/s1-c3',
                'gen2-boss-aquamentus/s1', 'gen2-boss-dodongo/s1', 'gen2-boss-digdogger/s1-c1', 'gen2-boss-gohma/s1',
                'gen2-ganon/s1'],
    # 2.0.1.x's reinforcement arms (round40.md §7c, §7d): the student of the copied teachers, held to them.
    '2.0.1.x-arms': sorted(f'gen1-one/{p.name}' for p in (STORE / 'gen1-one').glob('ppo-*') if (p / 'run.json').is_file()),
}


def git(*args, check=True, repo=ROOT) -> str:
    out = subprocess.run(['git', '-C', str(repo), *args], check=check, capture_output=True, text=True)
    return out.stdout


def table_age(commit: str, path: str, repo=ROOT) -> str:
    """When the data table at ``path`` last changed at ``commit``: 'YYYY-MM-DD hash'."""
    line = git('log', '-1', '--date=short', '--format=%ad %h', commit, '--', path, check=False, repo=repo).strip()
    return line or 'absent'


def walks(names: list, records: list) -> str:
    """The walks that made the start states (``entry_states.json`` ``walk``, by its date) and how many each."""
    by_file = {r['file'][:-len('.state')]: r for r in records}
    count = Counter()
    for name in names:
        record = by_file.get(name)
        count[(record.get('walk') or record.get('how') or '?')[:6] if record else 'no record'] += 1
    return ', '.join(f'{k} ×{v}' for k, v in sorted(count.items()))


def resolve(patterns, names) -> list:
    prefix = f'{ROUTE}_'
    out = set()
    for pattern in patterns:
        pattern = pattern if pattern.startswith(prefix) else prefix + pattern
        out.update(n for n in names if fnmatch.fnmatchcase(n, pattern))
    return sorted(out)


class Health:
    """``triforce.lab.health`` verdicts, a run judged once (None when this checkout has no health check)."""

    def __init__(self):
        try:
            from triforce.lab import health   # pylint: disable=import-outside-toplevel
        except ImportError:
            health = None
        self.module, self.runs = health, {}

    def verdict(self, ref: str, iteration=None) -> str:
        """'healthy' / 'FLAGGED' / 'unjudged' for a run's checkpoint (its final one: ``iteration`` None)."""
        if self.module is None:
            return 'no health check in this checkout'
        try:
            run_dir, at = self.module.locate(self.module.resolve_run(ref))
        except (SystemExit, ValueError, FileNotFoundError) as error:
            return f'not judged ({error})'
        at = iteration if iteration is not None else at
        key = (str(run_dir), at)
        if key not in self.runs:
            try:
                judged = self.module.judge_run(run_dir, extra=[at] if at is not None else [])
            except (ValueError, FileNotFoundError) as error:
                self.runs[key] = f'not judged ({error})'
            else:
                state = judged['checkpoints'][at if at is not None else judged['final']]['healthy']
                self.runs[key] = 'unjudged' if state is None else 'healthy' if state else 'FLAGGED'
        return self.runs[key]


def store_rows(ref: str, health: Health) -> dict:
    run = STORE / ref
    record = json.loads((run / 'run.json').read_text())
    manifest = record['manifest']
    code = manifest['code']
    commit = code['commit']
    names = [Path(p).stem for p in git('ls-tree', '--name-only', commit, 'triforce/states/').split()
             if p.endswith('.state')]
    records = json.loads(git('show', f'{commit}:triforce/states/entry_states.json'))
    network = (manifest['task'].get('group') or {}).get('network') or {}
    arch = network.get('arch_config') or record.get('model_config') or {}
    tasks = []
    for key, task in manifest['task']['tasks'].items():
        effective = task['effective']
        data = manifest.get('data', {}).get('tasks', {}).get(key, {})
        curriculum = data.get('curriculum') or {}
        harvested = data.get('harvested') or {}
        clips = effective.get('clips') or {}
        tasks.append({
            'key': key,
            'clips': f"{'on' if clips.get('enabled') else 'OFF'}, off_share {clips.get('off_share')}",
            'harvested': (f"{harvested.get('fraction')} of {Path(harvested.get('dir', '?')).parent.name}"
                          if harvested else '–'),
            'curriculum': (f"{curriculum.get('tracks')} tracks, {len(curriculum.get('untracked') or [])} untracked"
                           if (effective.get('curriculum') or {}).get('enabled') else 'off'),
            'walks': walks(resolve(effective.get('start_states') or [], names), records),
        })
    demos = sorted({Path(d['file']).parent.name for d in manifest.get('data', {}).get('demos') or []})
    training = manifest.get('training') or {}
    rehearse = training.get('rehearse') or {}
    teacher = training.get('teacher') or {}
    teachers = []
    for key, ident in sorted((record.get('teacher_ids') or {}).items()):
        weight = (teacher.get('weights') or {}).get(key, 1.0)
        ref_t = f"{ident['family']}/{ident['run']}"
        teachers.append(f"{key}={ref_t}@it{ident['iterations']} w{weight:g}: "
                        f"{health.verdict(ref_t, ident['iterations'])}")
    rehearsed = rehearsal(record, rehearse) if rehearse else '–'
    checkpoint = record.get('checkpoint') or {}
    return {
        'run': ref, 'commit': f"{code.get('branch')} {commit[:8]} ({code.get('version')})",
        'network': f"{network.get('arch') or record.get('arch')} {arch.get('hidden_dim', '?')} "
                   f"{'/'.join(arch.get('tokens') or [])}",
        'chain_hp': table_age(commit, f'triforce/chain_hp.{ROUTE}.json'),
        'demos': ', '.join(demos) or '–', 'tasks': tasks, 'teachers': teachers, 'rehearse': rehearsed,
        'mode': training.get('mode', '?'), 'health': health.verdict(ref, checkpoint.get('iteration')),
    }


def cache_keys(cache: str, sha256: str):
    """The keys of a rehearsal cache named by a relative path: the ``cache.json`` of that path in any worktree whose
    content is the one the run recorded (None when no worktree keeps it)."""
    for path in sorted(Path(os.path.expanduser('~/git')).glob(f'triforce-*/{cache}/cache.json')):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == sha256:
            return json.loads(data)['keys']
    return None


def freed_before(record: dict) -> dict:
    """Keys an ancestor of this run (its ``--load`` chain) trained free (teacher weight 0) -> the ancestor."""
    freed, parent, seen = {}, record.get('parent'), set()
    while parent and (parent.get('family'), parent.get('run')) not in seen:
        seen.add((parent.get('family'), parent.get('run')))
        path = STORE / parent['family'] / parent['run'] / 'run.json'
        if not path.is_file():
            break
        ancestor = json.loads(path.read_text())
        weights = ((ancestor['manifest'].get('training') or {}).get('teacher') or {}).get('weights') or {}
        for key in ancestor.get('families') or []:
            if weights.get(key) == 0:
                freed.setdefault(key, f"{parent['family']}/{parent['run']}")
        parent = ancestor.get('parent')
    return freed


def rehearsal(record: dict, rehearse: dict) -> str:
    """The keys a run rehearsed (``--rehearse-keys``, or the default: every cache key outside ``--families``) and
    those of them an ancestor had freed (round40.md §7d: a1 pulled them back to their teachers)."""
    keys = rehearse.get('keys')
    how = 'named'
    if keys is None:
        how = 'the default, every cache key outside --families'
        cached = cache_keys(rehearse.get('cache', ''), rehearse.get('cache_json_sha256', ''))
        keys = None if cached is None else [k for k in cached if k not in (record.get('families') or [])]
    text = f"{rehearse.get('cache')} ×{rehearse.get('coeff')}, {how}"
    if keys is None:
        return text + ' (cache not found)'
    text += f": {len(keys)} keys"
    pulled = sorted(k for k in keys if k in freed_before(record))
    return text + (f"; **rehearses keys an ancestor freed: {', '.join(pulled)}**" if pulled else '')


def tree_rows(path: str) -> dict:
    sys.path.insert(0, str(Path(path).resolve()))
    from triforce import paths   # pylint: disable=import-outside-toplevel
    from triforce.lab.collect import route_only, task_yaml   # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist          # pylint: disable=import-outside-toplevel
    tree = Path(path)
    names = sorted(p.stem for p in (tree / 'triforce/states').glob('*.state'))
    records = json.loads((tree / 'triforce/states/entry_states.json').read_text())
    tasks = []
    for yaml in sorted((tree / 'specialists' / ROUTE).glob('*.yaml')):
        if yaml.stem.startswith('_'):
            continue
        key = f'{yaml.stem}@{ROUTE}'
        config = route_only(load_specialist(task_yaml(key)).replace(curriculum={'enabled': False}), ROUTE)
        effective = load_specialist(task_yaml(key)).to_dict()
        clips = effective.get('clips') or {}
        curriculum = effective.get('curriculum') or {}
        source = curriculum.get('trajectories') or str(paths.data_dir('trajectories') / yaml.stem)
        tasks.append({
            'key': key, 'clips': f"{'on' if clips.get('enabled') else 'OFF'}, off_share {clips.get('off_share')}",
            'harvested': str(effective.get('harvested_fraction')),
            'curriculum': (f"{source} ({len(curriculum.get('untracked') or [])} untracked)"
                           if curriculum.get('enabled') else 'off'),
            'walks': walks(resolve(config.to_dict().get('start_states') or [], names), records),
        })
    head = git('rev-parse', 'HEAD', check=False, repo=tree).strip()
    return {'run': f'tree:{path}', 'commit': head[:8], 'network': '(groups.yaml network:)',
            'chain_hp': table_age('HEAD', f'triforce/chain_hp.{ROUTE}.json', repo=tree),
            'demos': str(paths.data_dir('demos')),
            'tasks': tasks, 'teachers': [], 'rehearse': '(the command line)', 'mode': '–', 'health': '–'}


def render(rows: list, command: str) -> str:
    out = ['# Training inputs', '', f'`{command}`', '',
           '| run | code | network | final ckpt health | chain_hp table | demos | rehearsal |',
           '|---|---|---|---|---|---|---|']
    for r in rows:
        out.append(f"| {r['run']} | {r['commit']} | {r['network']} | {r['health']} | {r['chain_hp']} | {r['demos']} | "
                   f"{r['rehearse']} |")
    out += ['', '## Tasks', '', '| run | task | clips | harvested | curriculum | start states by walk |',
            '|---|---|---|---|---|---|']
    for r in rows:
        for t in r['tasks']:
            out.append(f"| {r['run']} | {t['key']} | {t['clips']} | {t['harvested']} | {t['curriculum']} | "
                       f"{t['walks']} |")
    held = [r for r in rows if r['teachers']]
    if held:
        out += ['', '## Teachers held (the health check of the checkpoint each run held)', '']
        for r in held:
            out.append(f"- {r['run']}: " + '; '.join(r['teachers']))
    return '\n'.join(out) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--preset', action='append', default=[], choices=sorted(PRESETS))
    parser.add_argument('--run', action='append', default=[], metavar='NAME/RUN')
    parser.add_argument('--tree', action='append', default=[], metavar='PATH')
    parser.add_argument('--out', default=None)
    args = parser.parse_args(argv)
    health = Health()
    rows = [store_rows(ref, health) for preset in args.preset for ref in PRESETS[preset]]
    rows += [store_rows(ref, health) for ref in args.run]
    rows += [tree_rows(path) for path in args.tree]
    shown = [a for i, a in enumerate(sys.argv[1:]) if a != '--out' and (i == 0 or sys.argv[i] != '--out')]
    text = render(rows, ' '.join(['scripts/training_inputs.py'] + shown))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding='utf-8')
        print(f'wrote {args.out}')
    else:
        sys.stdout.write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())

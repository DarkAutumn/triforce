#!/usr/bin/env python3
"""What a training consumed besides its task's draws (docs/training-preflight.md): the code, the network, the clips
switch, the start states' walk, the curriculum (tracks, declared untracked doors), harvested states, demonstrations,
the fitted ``chain_hp`` table's age against the last walk and route change (and, for the running checkout, what the
table says it was fitted from and under which route and walk), the teachers it held or copied and their
health, and the keys it rehearsed (with those an earlier arm had freed); for the running checkout's task files the
2.0.3.0 start rules (the model each task's arrivals come from, a draw that differs from the generation's without a
reason, a staged kill without evidence, a harvested folder it may not draw: in bold); and, for a PPO arm about to
train, the rooms each key plays on the route against the rooms its task starts in.

Read-only. Run it from a generation's checkout with that checkout's venv (``triforce.lab.health`` judges the
teachers: r41-int and later), through the queue (it reads every run's ``metrics.jsonl``):

    triforce job run --priority 1 --agent A --task T --subtask inputs --desc '...' --timeout 20m -- \\
      .venv/bin/python scripts/training_inputs.py [--preset 2.0.2.0] [--run NAME/RUN ...] [--tree .] \\
      [--plays KEY[=TASK_YAML] ...] [--out FILE]

- ``--run NAME/RUN``: finished store runs, from their ``run.json`` (``manifest``), their code's ``entry_states.json``,
  ``routes.yaml`` and ``chain_hp`` table (read from git at the recorded commit), and ``triforce.lab.health`` for each
  teacher (``teacher_ids``: the run and iteration it held) and for the run itself.
- ``--tree .``: the running checkout's ``specialists/<route>/*.yaml`` as they would train now (no teachers: those are
  the command line's; ``lab.train`` prints them and refuses a flagged one). Another checkout's path is refused.
- ``--plays KEY[=TASK_YAML]``: the rooms the route plays KEY in, the rooms its task starts in (seed states, and the
  harvested folder when the task draws one), and the rooms it plays but never starts in. TASK_YAML is the task the
  arm will pass (a PPO arm's overlay); default the key's own task.
- ``--preset NAME``: a version's stage-1 ships (``preflight_presets.py``), or ``2.0.1.x-arms``.
"""

import argparse
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from preflight_presets import ROUTE, RUNS as STORE, SHIPS

ROOT = Path(__file__).resolve().parent.parent
PRESETS = {
    **SHIPS,
    # 2.0.1.x's reinforcement arms (round40.md §7c, §7d): the student of the copied teachers, held to them.
    '2.0.1.x-arms': sorted(f'gen1-one/{p.name}' for p in (STORE / 'gen1-one').glob('ppo-*') if (p / 'run.json').is_file()),
}
ROOM_OF_STATE = re.compile(r'(?:^|_)(\d)_([0-9a-f]{2})(cave)?')


def git(*args, check=True, repo=ROOT) -> str:
    out = subprocess.run(['git', '-C', str(repo), *args], check=check, capture_output=True, text=True)
    return out.stdout


def changed(commit: str, path: str, repo=ROOT) -> tuple:
    """(date, short hash) of the last change to ``path`` at ``commit``; ('', '') when absent."""
    line = git('log', '-1', '--date=short', '--format=%ad %h', commit, '--', path, check=False, repo=repo).split()
    return tuple(line) if len(line) == 2 else ('', '')


def table_age(commit: str, repo=ROOT) -> str:
    """The ``chain_hp`` table's last change, and whether it is older than the last walk (``entry_states.json``) or
    route change (``routes.yaml``) of the same code: a table made from older chains than the states it trains on."""
    table, walk, route = (changed(commit, p, repo) for p in
                          (f'triforce/chain_hp.{ROUTE}.json', 'triforce/states/entry_states.json',
                           'triforce/routes.yaml'))
    if not table[0]:
        return 'absent'
    older = [f'{what} ({when[0]})' for what, when in (('the walk', walk), ('the route', route)) if when[0] > table[0]]
    return f"{table[0]} {table[1]}" + (f"; **older than {' and '.join(older)}**" if older else '')


def walks(names: list, records: list) -> str:
    """The walks that made the start states (``entry_states.json`` ``walk``, by its date) and how many each."""
    by_file = {r['file'][:-len('.state')]: r for r in records}
    count = Counter()
    for name in names:
        record = by_file.get(name)
        count[(record.get('walk') or record.get('how') or '?')[:6] if record else 'no record'] += 1
    return ', '.join(f'{k} ×{v}' for k, v in sorted(count.items()))


def formats(files) -> str:
    """The state files' formats and how many each (``_native.state_info``): ``TFZSTATE 6`` holds the machine alone,
    ``TFZSTATE 7+watch`` the observation's memory beside it (play from the file starts with it), ``TFZSTATE 7`` a
    version 7 file without one."""
    from triforce import _native   # pylint: disable=import-outside-toplevel
    count = Counter()
    for file in files:
        info = _native.state_info(Path(file).read_bytes())
        count[f"TFZSTATE {info['version']}" + ('+watch' if info['watch'] is not None else '')] += 1
    return ', '.join(f'{k} ×{v}' for k, v in sorted(count.items())) or 'no files'


def resolve(patterns, names) -> list:
    prefix = f'{ROUTE}_'
    out = set()
    for pattern in patterns:
        pattern = pattern if pattern.startswith(prefix) else prefix + pattern
        out.update(n for n in names if fnmatch.fnmatchcase(n, pattern))
    return sorted(out)


def running_checkout() -> Path:
    """The checkout whose ``triforce`` package this process imports (its venv's editable install)."""
    import triforce   # pylint: disable=import-outside-toplevel
    return Path(triforce.__file__).resolve().parent.parent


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
            return 'NOT JUDGED: this checkout has no triforce.lab.health (run from r41-int or later)'
        try:
            run_dir, at = self.module.locate(self.module.resolve_run(ref))
        except (SystemExit, ValueError, FileNotFoundError) as error:
            return f'NOT JUDGED ({error})'
        at = iteration if iteration is not None else at
        key = (str(run_dir), at)
        if key not in self.runs:
            try:
                judged = self.module.judge_run(run_dir, extra=[at] if at is not None else [])
            except (ValueError, FileNotFoundError) as error:
                self.runs[key] = f'NOT JUDGED ({error})'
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
    repair = record.get('repair') or {}
    met, done = repair.get('met') or {}, 'neutralised' if repair.get('applied') else 'left as it is'
    unmet = [f"{', '.join(map(str, found))}" for found in (met.get('columns') or {}).values()]
    unmet += [f"{len(found)} codes of {key}" for key, found in (met.get('codes') or {}).items()]
    return {
        'run': ref, 'commit': f"{code.get('branch')} {commit[:8]} ({code.get('version')})",
        'network': f"{network.get('arch') or record.get('arch')} {arch.get('hidden_dim', '?')} "
                   f"{'/'.join(arch.get('tokens') or [])}"
                   + (f"; untrained in its parent, {done}: {'; '.join(unmet)}" if unmet else ''),
        'chain_hp': table_age(commit),
        'demos': ', '.join(demos) or '–', 'tasks': tasks, 'teachers': teachers, 'rehearse': rehearsed,
        'mode': training.get('mode', '?'), 'health': health.verdict(ref, checkpoint.get('iteration')),
    }


def cache_keys(cache: str, sha256: str):
    """The keys of a rehearsal cache: its ``cache.json`` as named (absolute, or relative to this directory), else that
    relative path in any worktree, whose content is the one the run recorded (None when none keeps it)."""
    candidates = [Path(cache) / 'cache.json']
    candidates += sorted(Path(os.path.expanduser('~/git')).glob(f'triforce-*/{cache}/cache.json'))
    for path in candidates:
        if path.is_file():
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
        return text + ': **the freed-keys check did not run (no cache.json with the recorded hash found)**'
    text += f": {len(keys)} keys"
    pulled = sorted(k for k in keys if k in freed_before(record))
    return text + (f"; **rehearses keys an ancestor freed: {', '.join(pulled)}**" if pulled else '')


def require_running(path: str) -> Path:
    if Path(path).resolve() != running_checkout():
        raise SystemExit(f"{path}: this process loads tasks with {running_checkout()}'s code; run that checkout's "
                         f"own venv from inside it")
    return Path(path)


def start_rules(key: str, effective: dict, harvested: str) -> str:
    """The 2.0.3.0 start rules for a task file of the running checkout (``triforce.starts``,
    ``triforce.arrivals``), in a cell: the model its arrivals come from, the store snapshot it names (bold: the store
    does not hold it), the hearts and bombs draws that differ from the generation's (bold: no reason given), staged
    kills (bold: no evidence), and why it may not draw its harvested folder (``harvested``, the one it draws)."""
    from triforce import starts                          # pylint: disable=import-outside-toplevel
    from triforce.arrivals import harvest_model, harvest_problems  # pylint: disable=import-outside-toplevel
    from triforce.inputs import named_snapshot_missing   # pylint: disable=import-outside-toplevel
    found = starts.task_problems(key, effective)
    defaults = starts.generation_defaults(ROUTE)
    cell = [f"arrivals_from {effective.get('arrivals_from') or 'none named'}"]
    if effective.get('harvested_from'):
        cell.append(f"harvested_from {effective['harvested_from']}")
    missing = named_snapshot_missing(key, effective.get('harvested_snapshot'))
    if effective.get('harvested_snapshot'):
        cell.append(f"**{missing}**" if missing else f"harvested_snapshot {effective['harvested_snapshot']}")
    for override in starts.draw_overrides(effective, defaults):
        text = f"{override['setting']} {json.dumps(override['value'])}"
        cell.append(text if override['reason'] else f"**{text}: no reason**")
    cell += [f"reason for {setting}, drawn as the generation does" for setting in found['idle_reasons']]
    for entry in starts.staged(effective):
        text = f"kills staged at {entry['room']}"
        cell.append(text if entry['evidence'] else f"**{text}: no evidence**")
    if found['ungoverned']:
        cell.append("**not under the generation's staged-kill switch (does not extend _generation.yaml)**")
    if (effective.get('harvested_fraction') or 0) > 0 and missing is None:
        cell += [f"**{problem}**" for problem in
                 harvest_problems(Path(harvested).parent, harvest_model(effective),
                                  effective.get('state_routes'))]
    return '; '.join(cell)


def table_says(tree: Path, named: set) -> str:
    """What the checkout's fitted table says about itself against the models its tasks name
    (``triforce.chain_hp.table_problems``: the old format, another model, a route or walk changed since the fit)."""
    from triforce.chain_hp import table_problems         # pylint: disable=import-outside-toplevel
    path = tree / f'triforce/chain_hp.{ROUTE}.json'
    if not path.is_file():
        return ''
    table = json.loads(path.read_text(encoding='utf-8'))
    problems = sorted({problem for model in (named or {None}) for problem in table_problems(table, model, ROUTE)})
    fitted = (table.get('provenance') or {}).get('model')
    return (f"; fitted from {fitted}" if fitted else '') + ''.join(f"; **{problem}**" for problem in problems)


def tree_rows(path: str, data: dict) -> dict:
    """``data``: the snapshots the launch will name (``--data``); without one a task reads the store's current."""
    tree = require_running(path)
    from triforce import paths   # pylint: disable=import-outside-toplevel
    from triforce.lab import groups                          # pylint: disable=import-outside-toplevel
    from triforce.lab.collect import demos_folder, room_task, route_only, task_yaml, with_data   # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist          # pylint: disable=import-outside-toplevel
    names = sorted(p.stem for p in (tree / 'triforce/states').glob('*.state'))
    records = json.loads((tree / 'triforce/states/entry_states.json').read_text())
    tasks, named = [], set()
    # Every route part's task, then every room teacher's (groups.yaml's room members: the group's task file), each cut
    # by ``room_task`` as ``lab.train --group`` cuts it (a room member to its room, a family member without the rooms
    # other teachers hold).
    loaded = groups.load().values()
    beside = {key: list(group.rooms_elsewhere) for group in loaded for key in group.members}
    entries = [(f'{yaml.stem}@{ROUTE}', task_yaml(f'{yaml.stem}@{ROUTE}'))
               for yaml in sorted((tree / 'specialists' / ROUTE).glob('*.yaml')) if not yaml.stem.startswith('_')]
    entries += [(key, str(tree / group.tasks[key]) if key in group.tasks else task_yaml(key))
                for group in loaded for key in group.members if groups.member_room(key)]
    for key, yaml in entries:
        task = with_data(load_specialist(yaml), data)
        config = room_task(route_only(task.replace(curriculum={'enabled': False}), ROUTE), key,
                           [key, *beside.get(key, ())])
        effective = task.to_dict()
        clips = effective.get('clips') or {}
        curriculum = effective.get('curriculum') or {}
        source = curriculum.get('trajectories') or str(paths.data_dir('trajectories') / task.name)
        harvested = task.harvested_dir()     # the task's harvested_states, its harvested_snapshot's, else the rule's
        spec = effective.get('ram_randomization') or {}
        if spec.get('chain_hp') or spec.get('chain_bombs'):
            named.add(effective.get('arrivals_from'))
        seeds = resolve(config.to_dict().get('start_states') or [], names)
        points = sorted(Path(source).glob('*/[0-9][0-9][0-9][0-9].state')) if curriculum.get('enabled') else []
        tasks.append({
            'key': key, 'clips': f"{'on' if clips.get('enabled') else 'OFF'}, off_share {clips.get('off_share')}",
            'harvested': f"{effective.get('harvested_fraction')} of {harvested}",
            'curriculum': (f"{source} ({len(curriculum.get('untracked') or [])} untracked; track points "
                           f"{formats(points)})" if curriculum.get('enabled') else 'off'),
            'walks': (walks(seeds, records) + '; '
                      + formats(tree / 'triforce/states' / f'{name}.state' for name in seeds)),
            'rules': start_rules(key, effective, harvested),
        })
    head = git('rev-parse', 'HEAD', check=False, repo=tree).strip()
    return {'run': f'tree:{path}', 'commit': head[:8], 'network': '(groups.yaml network:)',
            'chain_hp': table_age('HEAD', repo=tree) + table_says(tree, named), 
            'demos': str(demos_folder(data) or paths.data_dir('demos')),
            'tasks': tasks, 'teachers': [], 'rehearse': '(the command line)', 'mode': '–', 'health': '–'}


def room_of(name: str):
    """(level, room, in a cave) a state file's name stands for: '7_1bw_0', 'd3first_0_2fcave_0', '1_23s_h5000_57'."""
    match = ROOM_OF_STATE.search(name[len(ROUTE) + 1:] if name.startswith(f'{ROUTE}_') else name)
    return None if match is None else (int(match[1]), int(match[2], 16), bool(match[3]))


def plays(spec: str) -> list:
    """The rooms the route plays a key in against the rooms its task starts in (``--plays``)."""
    from triforce._native import route_steps                 # pylint: disable=import-outside-toplevel
    from triforce.lab.collect import route_only, task_yaml   # pylint: disable=import-outside-toplevel
    from triforce.specialist import load_specialist          # pylint: disable=import-outside-toplevel
    key, _, yaml = spec.partition('=')
    family = key.split('@')[0]
    played = {(s['level'], s['room'], s['in_cave']) for s in route_steps(ROUTE) if s['specialist'] == family}
    checkout = running_checkout()
    names = sorted(p.stem for p in (checkout / 'triforce/states').glob('*.state'))
    config = load_specialist(yaml or task_yaml(key))
    seeds = resolve(route_only(config.replace(curriculum={'enabled': False}), ROUTE).to_dict().get('start_states')
                    or [], names)
    effective = config.to_dict()
    started = {room_of(n) for n in seeds} - {None}
    harvested = []
    if (effective.get('harvested_fraction') or 0) > 0:      # the folder the pool draws (harvested_dir's rule)
        harvested = [p.stem for p in Path(config.harvested_dir()).glob(f'{ROUTE}_*.state')]
        started |= {room_of(n) for n in harvested} - {None}
    name = lambda r: f"{r[0]}x{r[1]:02x}" + (' cave' if r[2] else '')
    missing = sorted(played - started)
    return [f"| {key} | {yaml or task_yaml(key)} | {', '.join(map(name, sorted(played)))} | {len(seeds)} seed, "
            f"{len(harvested)} harvested | {', '.join(map(name, missing)) or 'none'} |"]


def render(rows: list, play_rows: list, command: str) -> str:
    out = ['# Training inputs', '', f'`{command}`', '']
    if rows:
        out += ['| run | code | network | final ckpt health | chain_hp table | demos | rehearsal |',
                '|---|---|---|---|---|---|---|']
        for r in rows:
            out.append(f"| {r['run']} | {r['commit']} | {r['network']} | {r['health']} | {r['chain_hp']} | "
                       f"{r['demos']} | {r['rehearse']} |")
        out += ['', '## Tasks', '',
                '| run | task | clips | harvested | curriculum | start states by walk | start rules |',
                '|---|---|---|---|---|---|---|']
        for r in rows:
            for t in r['tasks']:
                out.append(f"| {r['run']} | {t['key']} | {t['clips']} | {t['harvested']} | {t['curriculum']} | "
                           f"{t['walks']} | {t.get('rules', '–')} |")
        held = [r for r in rows if r['teachers']]
        if held:
            out += ['', '## Teachers held (the health check of the checkpoint each run held)', '']
            for r in held:
                out.append(f"- {r['run']}: " + '; '.join(r['teachers']))
    if play_rows:
        out += ['', '## Rooms each key plays against the rooms its task starts in', '',
                '| key | task | rooms the route plays it in | starts | played, never a start |', '|---|---|---|---|---|']
        out += play_rows
    return '\n'.join(out) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--preset', action='append', default=[], choices=sorted(PRESETS))
    parser.add_argument('--run', action='append', default=[], metavar='NAME/RUN')
    parser.add_argument('--tree', action='append', default=[], metavar='PATH', help="the running checkout (.)")
    parser.add_argument('--data', action='append', default=[], metavar='KIND=NAME',
                        help="read a tree's tasks from this store snapshot, as the launch will (lab.train --data)")
    parser.add_argument('--plays', action='append', default=[], metavar='KEY[=TASK_YAML]')
    parser.add_argument('--out', default=None)
    args = parser.parse_args(argv)
    health = Health()
    rows = [store_rows(ref, health) for preset in args.preset for ref in PRESETS[preset]]
    rows += [store_rows(ref, health) for ref in args.run]
    from triforce.lab.collect import data_options            # pylint: disable=import-outside-toplevel
    rows += [tree_rows(path, data_options(args.data)) for path in args.tree]
    play_rows = [row for spec in args.plays for row in plays(spec)]
    given = sys.argv[1:] if argv is None else argv
    shown = [a for i, a in enumerate(given) if a != '--out' and (i == 0 or given[i - 1] != '--out')]
    text = render(rows, play_rows, ' '.join(['scripts/training_inputs.py'] + shown))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding='utf-8')
        print(f'wrote {args.out}')
    else:
        sys.stdout.write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())

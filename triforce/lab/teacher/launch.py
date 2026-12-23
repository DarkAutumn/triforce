"""The launch plan of a generation's teachers: lanes by GPU memory, every read chained behind its training, room
teachers as chained continuations (docs/lab.md "Judging a teacher"; 2.0.6.0's ``launch.sh``, ``queueall.sh`` and
``chain-og.sh``).

**The plan file** (YAML)::

    agent: Stage1Run207            # the queue's --agent and --task for every job
    task: 2.0.7.0
    worktree: ~/git/triforce-gen80 # the frozen worktree every job runs from
    out: target/s1run              # reads/, sweeps/, exit/ and queued.tsv (relative to the worktree)
    harvest: 261219-gen7h          # the arrivals every read plays
    prefix: gen8                   # runs are <prefix>-<group>/<run>
    heavy_gb: 6.0                  # a peak at or above it is a heavy training (default)
    train: [--data, harvested=261219-gen7h, --seed, 4101]      # lab.train arguments of every teacher
    reads: {episodes: 1, seed: 3000, refs: {gen7: 'reads/g7/*/', games: 'games:ref/games.json'},
            sweep: {last: 4, episodes: 2}}
    teachers:
      - {group: walkers, run: r1, train: [--same-recipe-as, gen7-walkers/r2, --iterations, 2564, --parallel, 18],
         exit: {base_records: gen7-walkers/r2}}
      - {group: darknut-5x05, run: c1, continues: darknut, train: [--iterations, 600, --parallel, 20]}

**Lanes** (``lanes``; the owner, Dec 20, after two 9 GB trainings side by side filled the 24.5 GB card): the heavy
teachers go one after another in one lane, the light ones in another beside it, each training ``--after`` the one
before it in its lane (however that ended: a failed training does not hold the lane).  A teacher's memory is its
group's peak in the queue's speed records (``peaks_of``: ``triforce job speed``'s ``gpu_peak_mb``), else the peak of
trainings with as many games (``--parallel``), else the plan's ``gpu_gb``; with none of them it is heavy, and the plan
says so.

**Reads** run whoever is awake: behind each training, ``--after`` it ``--after-ok``, its play from the arrivals with
replays and its table (``teacher play``), its exit check (``teacher_check``, where the plan names a base), its late
sweep (``teacher sweep``), and behind the play the bomb read (``teacher bombs``).

**A room teacher continues its group's network** (decisions 2026-12-20: from scratch alone the Olive Garden never
learned): ``continues: GROUP`` makes its training load ``<prefix>-GROUP/<run>``.  ``lab.train`` resolves ``--load``
when the job is queued, and that run does not exist yet, so the plan queues a **fire** job instead, ``--after`` the
group's training ``--after-ok``: it runs ``teacher launch PLAN --only TEACHER --run``, which queues the continuation
at the end of its lane (after the last training ``queued.tsv`` records there) with its own reads.

``commands`` prints the queue commands as a shell script; ``run`` runs them, records every job id in
``<out>/queued.tsv`` (time, teacher, kind, job id, lane, subtask) and stops at the first that fails to queue."""

import fcntl
import re
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

HEAVY_GB = 6.0
QUEUE = Path.home() / 'git/triforce/.venv/bin/triforce'     # main's CLI (AGENTS.md: never a frozen worktree's own)
QUEUED = 'queued.tsv'
TIMEOUTS = {'read': '90m', 'exit': '60m', 'bombs': '40m', 'sweep': '90m', 'fire': '10m'}
DESC = 120                  # the queue's limit on --desc


class PlanError(Exception):
    """A plan that cannot be laid out (the message says what to change)."""


@dataclass
class Job:
    """One queue job of the plan: ``key`` (``train:walkers``), ``after`` the keys or job ids it waits for,
    ``after_ok`` whether each must have completed, ``command`` what runs after ``--``."""
    key: str
    teacher: str
    kind: str
    lane: str
    subtask: str
    desc: str
    command: list
    after: list = field(default_factory=list)
    after_ok: bool = False
    timeout: Optional[str] = None
    express: bool = False
    item: Optional[str] = None


# ------------------------------------------------------------------------------------------------ GPU memory

def _option(command: list, name: str) -> Optional[str]:
    return command[command.index(name) + 1] if name in command and command.index(name) + 1 < len(command) else None


def peaks_of(jobs: list) -> dict:
    """{'groups': {group: GB}, 'games': {games: GB}}: the highest GPU memory peak the queue recorded for the
    trainings of each ``--group`` and of each ``--parallel`` (``jobs``: the queue's rows with a ``speed`` report)."""
    groups, games = {}, {}
    for job in jobs:
        peak = (job.get('speed') or {}).get('gpu_peak_mb')
        command = job.get('command') or []
        if peak is None or not isinstance(command, (list, tuple)):
            continue
        command = [str(part) for part in command]
        if not any('lab.train' in part for part in command):
            continue
        gigabytes = float(peak) / 1024.0
        group = _option(command, '--group')
        if group:
            groups[group] = max(groups.get(group, 0.0), gigabytes)
        parallel = _option(command, '--parallel')
        if parallel and parallel.isdigit():
            games[int(parallel)] = max(games.get(int(parallel), 0.0), gigabytes)
    return {'groups': groups, 'games': games}


def read_peaks() -> dict:
    """``peaks_of`` the machine's queue (its db, read only)."""
    from ... import jobqueue as q   # pylint: disable=import-outside-toplevel
    con = q.connect()
    try:
        return peaks_of(q.read_jobs(con, "speed IS NOT NULL"))
    finally:
        con.close()


def memory(teacher: dict, peaks: dict) -> tuple[Optional[float], str]:
    """(a teacher's GPU memory in GB, where the figure is from): the plan's ``gpu_gb``, its group's recorded peak, the
    peak of trainings with as many games; (None, why) with none."""
    if teacher.get('gpu_gb') is not None:
        return float(teacher['gpu_gb']), "the plan's gpu_gb"
    group = teacher['group']
    if group in peaks.get('groups', {}) and not teacher.get('continues'):
        return peaks['groups'][group], f"the peak the queue recorded for {group}"
    parallel = _option([str(a) for a in teacher.get('train') or []], '--parallel')
    if parallel and parallel.isdigit() and int(parallel) in peaks.get('games', {}):
        return peaks['games'][int(parallel)], f"the peak of trainings with {parallel} games"
    if group in peaks.get('groups', {}):
        return peaks['groups'][group], f"the peak the queue recorded for {group}"
    return None, "no record of the group or of its games: taken as heavy (give gpu_gb)"


def lanes(config: dict, peaks: dict) -> dict:
    """{'heavy': [teacher], 'light': [teacher], 'memory': {group: (GB or None, source)}} in the plan's order."""
    limit = float(config.get('heavy_gb', HEAVY_GB))
    found = {'heavy': [], 'light': [], 'memory': {}}
    for teacher in config['teachers']:
        gigabytes, source = memory(teacher, peaks)
        found['memory'][teacher['group']] = (gigabytes, source)
        found['heavy' if gigabytes is None or gigabytes >= limit else 'light'].append(teacher)
    return found


# ------------------------------------------------------------------------------------------------ the plan

def load(path) -> dict:
    """The plan file, checked: ``PlanError`` names what is missing or wrong."""
    path = Path(path)
    try:
        config = yaml.safe_load(path.read_text(encoding='utf-8'))
    except (OSError, yaml.YAMLError) as error:
        raise PlanError(f"{path}: {error}") from None
    if not isinstance(config, dict):
        raise PlanError(f"{path}: not a plan (a mapping with agent, task, worktree, harvest, prefix, teachers)")
    for key in ('agent', 'task', 'worktree', 'harvest', 'prefix', 'teachers'):
        if not config.get(key):
            raise PlanError(f"{path}: `{key}` is missing")
    config['plan'] = str(path.resolve())
    config['worktree'] = str(Path(str(config['worktree'])).expanduser())
    out = Path(str(config.get('out') or 'target/s1run')).expanduser()
    config['out'] = str(out if out.is_absolute() else Path(config['worktree']) / out)
    seen = set()
    for teacher in config['teachers']:
        if not isinstance(teacher, dict) or not teacher.get('group') or not teacher.get('run'):
            raise PlanError(f"{path}: every teacher needs `group` and `run` (got {teacher!r})")
        if teacher['group'] in seen:
            raise PlanError(f"{path}: {teacher['group']} is there twice (a retrain is another plan, or another run)")
        seen.add(teacher['group'])
        if '--load' in [str(a) for a in teacher.get('train') or []] and teacher.get('continues'):
            raise PlanError(f"{path}: {teacher['group']} names both `continues` and --load: `continues` is its --load")
    for teacher in config['teachers']:
        if teacher.get('continues') and teacher['continues'] not in seen:
            raise PlanError(f"{path}: {teacher['group']} continues {teacher['continues']}, which the plan does not "
                            f"train (a continuation of an existing run takes --load in its `train`)")
    return config


def run_name(config: dict, teacher: dict) -> str:
    return f"{config['prefix']}-{teacher['group']}/{teacher['run']}"


def label(config: dict, teacher: dict) -> str:
    return run_name(config, teacher).replace('/', '-')


def _train(config: dict, teacher: dict) -> list:
    command = ['.venv/bin/python', '-m', 'triforce.lab.train', *[str(a) for a in config.get('train') or []],
               '--name', f"{config['prefix']}-{teacher['group']}", '--run-id', str(teacher['run']),
               '--group', teacher['group'], *[str(a) for a in teacher.get('train') or []]]
    if teacher.get('continues'):
        parent = next(t for t in config['teachers'] if t['group'] == teacher['continues'])
        command += ['--load', run_name(config, parent)]
    return command


def _path(config: dict, text: str) -> str:
    """A reference's folder or file of the plan: relative ones are under ``out``."""
    prefix, sep, rest = text.partition(':') if text.startswith('games:') else ('', '', text)
    path = Path(rest).expanduser()
    return f"{prefix}{sep}{path if path.is_absolute() else Path(config['out']) / path}"


def teacher_jobs(config: dict, teacher: dict, lane: str, after: list) -> list:
    """A teacher's training and every read chained behind it."""
    reads = config.get('reads') or {}
    timeouts = {**TIMEOUTS, **(reads.get('timeout') or {})}
    group, run, name = teacher['group'], run_name(config, teacher), label(config, teacher)
    out = Path(config['out'])
    item = None if teacher.get('item') is None else str(teacher['item'])
    train = f"train:{group}"
    how = f"continues {teacher['continues']}" if teacher.get('continues') else 'from scratch'
    if '--load' in [str(a) for a in teacher.get('train') or []]:
        how = f"from {_option([str(a) for a in teacher['train']], '--load')}"
    jobs = [Job(train, group, 'train', lane, f"{group}-{teacher['run']}",
                f"{run}: {how} ({Path(config['worktree']).name})", _train(config, teacher), list(after), False,
                item=item)]
    python = ['.venv/bin/python', '-m']
    play = python + ['triforce.lab.teacher', 'play', run, '--harvest', str(config['harvest']), '--out',
                     str(out / 'reads' / name), '--replays', '--episodes', str(reads.get('episodes', 1)),
                     '--seed', str(reads.get('seed', 3000))]
    for ref, source in (reads.get('refs') or {}).items():
        play += ['--ref', f"{ref}={_path(config, str(source))}"]
    jobs.append(Job(f"read:{group}", group, 'read', lane, f"read-{name}",
                    f"{run} from {config['harvest']}'s arrivals, with replays, beside its references", play, [train],
                    True, timeouts['read'], item=item))
    check = teacher.get('exit') or {}
    if check:
        command = python + ['triforce.lab.teacher_check', run, '--out', str(out / 'exit' / name)]
        if check.get('base_records'):
            command += ['--base-records', str(check['base_records'])]
        elif check.get('base'):
            command += ['--base', str(check['base'])]
            if check.get('base_code'):
                command += ['--base-code', str(Path(str(check['base_code'])).expanduser())]
        else:
            raise PlanError(f"{group}: its `exit` names neither `base` nor `base_records`")
        command += [str(a) for a in check.get('args') or []]
        jobs.append(Job(f"exit:{group}", group, 'exit', lane, f"exit-{name}",
                        f"Teacher exit check: {run} against {check.get('base_records') or check.get('base')}",
                        command, [train], True, timeouts['exit'], item=item))
    jobs.append(Job(f"bombs:{group}", group, 'bombs', lane, f"bombs-{name}",
                    f"Bomb read (wall and weapon, spoiled, charged swings) of {run}'s arrival replays",
                    python + ['triforce.lab.teacher', 'bombs', str(out / 'reads' / name), '--scan'],
                    [f"read:{group}"], True, timeouts['bombs'], item=item))
    swept = reads.get('sweep')
    if swept:
        command = python + ['triforce.lab.teacher', 'sweep', run, '--harvest', str(config['harvest']), '--out',
                            str(out / 'sweeps' / name), '--last', str(swept.get('last', 4)), '--episodes',
                            str(swept.get('episodes', 2)), '--seed', str(swept.get('seed', reads.get('seed', 3000)))]
        jobs.append(Job(f"sweep:{group}", group, 'sweep', lane, f"sweep-{name}",
                        f"{run}'s last {swept.get('last', 4)} checkpoints and its final from the arrivals, for the "
                        f"pick", command, [train], True, timeouts['sweep'], item=item))
    return jobs


def plan(config: dict, peaks: dict, only: Optional[str] = None, lane_last: Optional[dict] = None) -> dict:
    """The plan's jobs in the order they are queued: {'lanes', 'jobs', 'notes'}.  ``only``: one teacher (a fire job's
    call, or a relaunch): its training goes after the last training ``lane_last`` ({lane: job id}) records in its
    lane."""
    laid = lanes(config, peaks)
    notes = [f"{group}: {source}" for group, (gigabytes, source) in laid['memory'].items() if gigabytes is None]
    lane_of = {t['group']: lane for lane in ('heavy', 'light') for t in laid[lane]}
    jobs = []
    if only is not None:
        teacher = next((t for t in config['teachers'] if t['group'] == only), None)
        if teacher is None:
            raise PlanError(f"--only {only}: the plan has no such teacher "
                            f"({', '.join(t['group'] for t in config['teachers'])})")
        lane = lane_of[only]
        last = (lane_last or {}).get(lane)
        return {'lanes': laid, 'jobs': teacher_jobs(config, teacher, lane, [str(last)] if last else []),
                'notes': notes}
    for lane in ('heavy', 'light'):
        previous = None
        for teacher in laid[lane]:
            group = teacher['group']
            if teacher.get('continues'):
                jobs.append(Job(f"fire:{group}", group, 'fire', lane, f"fire-{group}",
                                f"Queue {run_name(config, teacher)} now that {teacher['continues']}'s run exists "
                                f"(its --load), at the end of the {lane} lane",
                                ['.venv/bin/python', '-m', 'triforce.lab.teacher', 'launch', config['plan'], '--only',
                                 group, '--run'], [f"train:{teacher['continues']}"], True, TIMEOUTS['fire'], True,
                                None if teacher.get('item') is None else str(teacher['item'])))
                continue
            jobs += teacher_jobs(config, teacher, lane, [previous] if previous else [])
            previous = f"train:{group}"
    # a fire job names its group's training, which may be queued in the other lane: every fire job goes last
    jobs = [job for job in jobs if job.kind != 'fire'] + [job for job in jobs if job.kind == 'fire']
    return {'lanes': laid, 'jobs': jobs, 'notes': notes}


def variable(key: str) -> str:
    return re.sub(r'[^A-Za-z0-9]+', '_', key).upper()


def queue_argv(config: dict, job: Job, ids: dict) -> list:
    """The ``triforce job run --detach`` call of a job; ``ids``: {key: job id or shell text} for its ``--after``."""
    argv = [str(config.get('queue') or QUEUE), 'job', 'run', '--detach', '--agent', str(config['agent']), '--task',
            str(config['task']), '--subtask', job.subtask, '--desc', job.desc[:DESC]]
    if job.item:
        argv += ['--item', job.item]
    if job.after:
        argv += ['--after', ','.join(str(ids.get(key, key)) for key in job.after)]
        if job.after_ok:
            argv.append('--after-ok')
    if job.express:
        argv.append('--express')
    if job.timeout:
        argv += ['--timeout', job.timeout]
    return argv + ['--', *job.command]


def commands(config: dict, found: dict) -> str:
    """The plan as a shell script: one ``triforce job run --detach`` a job, each id kept for the ``--after`` of the
    jobs behind it."""
    laid = found['lanes']
    lines = ['#!/bin/bash', f"# {config['task']}: the teachers' launch plan ({config['plan']}); "
                            f"`teacher launch PLAN --run` runs exactly this", 'set -e']
    for lane in ('heavy', 'light'):
        shown = []
        for teacher in laid[lane]:
            gigabytes, source = laid['memory'][teacher['group']]
            size = '? GB' if gigabytes is None else f"{gigabytes:.1f} GB"
            shown.append(f"{teacher['group']} ({size}: {source})" + (' [continues ' + teacher['continues'] + ']'
                                                                     if teacher.get('continues') else ''))
        lines.append(f"# {lane.upper()} lane, one after another: " + (' -> '.join(shown) or '(none)'))
    lines += [f"# Note: {note}" for note in found['notes']]
    lines.append(f"cd {shlex.quote(config['worktree'])}")
    ids = {job.key: f"${variable(job.key)}" for job in found['jobs']}
    for job in found['jobs']:
        argv = queue_argv(config, job, ids)
        text = ' '.join(part if re.fullmatch(r'[$A-Z_,0-9]+', part) and '$' in part else shlex.quote(part)
                        for part in argv)
        lines.append(f"{variable(job.key)}=$({text})")
    return '\n'.join(lines) + '\n'


# ------------------------------------------------------------------------------------------------ running it

def read_queued(path: Path) -> list:
    """``queued.tsv``'s rows: {'time', 'teacher', 'kind', 'job', 'lane', 'subtask'}."""
    if not Path(path).is_file():
        return []
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        parts = line.split('\t')
        if len(parts) >= 6 and parts[3].isdigit():
            rows.append(dict(zip(('time', 'teacher', 'kind', 'job', 'lane', 'subtask'), parts)))
    return rows


def last_trainings(rows: list) -> dict:
    """{lane: the job id of the last training queued there}."""
    return {row['lane']: row['job'] for row in rows if row['kind'] == 'train'}


def run(config: dict, peaks: dict, only: Optional[str] = None, log=print, call=None) -> list:
    """Queues the plan's jobs (``only``: one teacher's) and returns [(job, id)].  ``queued.tsv`` gets a row a job as
    it is queued, under a lock (two fire jobs may end together).  ``call(argv, cwd)`` -> the id the queue printed
    (default: runs it)."""
    def queue(argv: list, cwd: str) -> str:
        done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)
        found = re.findall(r'^\s*#?(\d+)\s*$', done.stdout, flags=re.M)
        if done.returncode != 0 or not found:
            raise PlanError(f"the queue did not take it (exit {done.returncode}): {done.stderr.strip()[-600:]}")
        return found[-1]

    call = call or queue
    out = Path(config['out'])
    out.mkdir(parents=True, exist_ok=True)
    queued = []
    with open(out / (QUEUED + '.lock'), 'w', encoding='utf-8') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        found = plan(config, peaks, only, last_trainings(read_queued(out / QUEUED)))
        ids: dict = {}
        for job in found['jobs']:
            try:
                ids[job.key] = call(queue_argv(config, job, ids), config['worktree'])
            except PlanError as error:
                raise PlanError(f"{job.key}: {error}; queued so far: "
                                f"{', '.join(f'{j.key} #{i}' for j, i in queued) or 'nothing'} "
                                f"({out / QUEUED})") from None
            queued.append((job, ids[job.key]))
            with open(out / QUEUED, 'a', encoding='utf-8') as file:
                file.write('\t'.join([time.strftime('%m-%d %H:%M'), job.teacher, job.kind, ids[job.key], job.lane,
                                      job.subtask]) + '\n')
            log(f"{job.key}: #{ids[job.key]}" + (f" after {', '.join('#' + str(ids.get(k, k)) for k in job.after)}"
                                                 f"{' (ok)' if job.after_ok else ''}" if job.after else ''))
    return queued
